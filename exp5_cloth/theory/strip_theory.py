"""The theory of the strip's flow: S(dx) from the mesh's own linear modes, T(h) from backward Euler (`discrete`) or
symplectic Euler (Euler).  The lattice (dof="trilinear"): S from the lattice's own modes (S_lattice).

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


def T_euler(h, w=None):
    """Symplectic Euler without damping (MuJoCo's Euler, the flex's damping zero): a mode of omega turns by theta a
    step, 2 sin(theta / 2) = omega h, so the mode reads as the continuum's w when omega = 2 sin(w h / 2) / h, and
    D* / (D S) = (sin(w h / 2) / (w h / 2))^2 = 1 - (w h)^2 / 12 + ...; no damping."""
    w = strip.omega_continuum() if w is None else w
    x = w * h / 2
    return float((np.sin(x) / x) ** 2) if x > 0 else 1.0


def T_lattice(h, a, w=None):
    """The lattice under `discrete`: the faces' stiffness implicit (backward Euler), the bending between them
    explicit (mjcloth).  On one mode, omega^2 = omega_i^2 + omega_e^2, the faces' part omega_i^2 = a w^2 (a, their
    share at D*: lattice_faces) and the bending's omega_e^2 = r (1 - a) w^2 at D* r: a step is
    v' = (v - h omega^2 x) / c, x' = x + h v', c = 1 + h^2 omega_i^2, with det 1 / c and cos theta =
    (1 + c - h^2 omega^2) / (2 sqrt c): the mode decays at s = ln(c) / (2 h) and turns at theta / h.  The fit reads
    the natural frequency sqrt((theta / h)^2 + s^2) (common.measure), so the mode reads as w when theta =
    h sqrt(w^2 - s^2): omega^2 = (1 + c - 2 sqrt(c) cos theta) / h^2 and D*(h) / D*(0) = r = (omega^2 - a w^2) /
    ((1 - a) w^2) = 1 - (1/12 - a/2) (w h)^2 / (1 - a) + ... (a = 0: T_euler).  Its damping ratio s / w is about
    a w h / 2."""
    w = strip.omega_continuum() if w is None else w
    if h <= 0:
        return 1.0
    c = 1 + a * (w * h) ** 2
    s = np.log(c) / (2 * h)
    theta = h * np.sqrt(w**2 - s**2)
    w2 = (1 + c - 2 * np.sqrt(c) * np.cos(theta)) / h**2
    return float((w2 - a * w**2) / ((1 - a) * w**2))


def lattice_strip(n, D_ratio=1.0, scale=1.0, lumped=False, **kw):
    """The strip as a lattice (mjcloth, dof="trilinear") of n cells along L, one more clamped at x <= 0: each layer
    given D_ratio D and Y / 2, so that the two layers together are the cloth's membrane.  Returns (the model, the
    mesh's points, the dofs (N, 2, 3), the vertices' masses: the sum of their two nodes')."""
    pts, tris, dx = strip.mesh("alternating", n)
    cy = max(1, int(round(strip.W / dx)))
    t_, E = C.thickness_and_E(C.D0 * D_ratio * scale, C.Y0 / 2 * scale)
    pins = np.where(pts[:, 0] <= 1e-12)[0]
    kw["extra_option"] = kw.get("extra_option", "") + " " + mjcloth.LATTICE_OPTION
    m = mjcloth.build(pts, tris, rho_a=C.RHO_A * scale, E=E, nu=C.NU, t=t_, pins=pins, area=(strip.L + dx) * strip.W,
                      lattice=(n + 1, cy), **kw)
    q = mjcloth.lattice_dofs(m, n + 1, cy)
    free = q[:, 0, 2] >= 0
    mass = np.zeros(len(pts))
    if lumped:
        mass = mjcloth.lump_lattice(m, pts, n + 1, cy, C.RHO_A * scale)
    else:
        mass[free] = 2 * m.body_mass[m.dof_bodyid[q[free, 0, 2]]]
    return m, pts, q, mass


LATTICE_EPS = 1e-9      # m, the difference step of a lattice's stiffness: far under the layers' gap (at 1e-7 S is 0.3 % off)


def S_lattice(n, lumped=False, full=False, D_ratio=1.0, gap=None):
    """(omega_continuum / omega)^2 of the lattice strip's first bending mode with each layer given D_ratio D, from
    MuJoCo's own masses and the tangent of its elastic force at rest on every node's dofs (linear.stiffness).  The
    lattice's twist is soft, so the strip's lowest mode is its torsion; the bending mode is the one whose mid-plane
    is the cantilever's shape.  full: also (omega of the torsion over the continuum's bending omega, the overlap of
    the bending mode).  S moves with mjcloth.GAP, by -1.4 % a micrometre at 1 cm."""
    m, pts, q, _ = lattice_strip(n, D_ratio, lumped=lumped, integrator="Euler", gap=gap)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    free = q[:, 0, 2] >= 0
    dofs = q[free].reshape(-1)
    K = linear.stiffness(m, d, dofs, eps=LATTICE_EPS)
    w, V = linear.modes(K, m.body_mass[m.dof_bodyid[dofs]], k=6)
    V = V.reshape(free.sum(), 2, 3, -1)
    mid = V[:, :, 2].mean(1)                                    # the mid-plane's out-of-plane motion, (vertices, modes)
    shape = strip.phi(pts[free, 0])
    overlap = np.abs(shape @ mid) / np.linalg.norm(shape) / np.linalg.norm(mid, axis=0)
    i = int(np.argmax(overlap))
    assert overlap[i] > 0.99, f"no bending mode among the lowest: overlaps {overlap}"
    S = float((strip.omega_continuum() / w[i]) ** 2)
    return (S, float(w[1 - i] / strip.omega_continuum()), float(overlap[i])) if full else S


def D_lattice(n, lumped=False, gap=None):
    """D* / D of the lattice strip: the rigidity of each layer at which its bending mode has the continuum's
    frequency.  Not S at D: the layers are joined along the rim, and that part of the mode's stiffness is the
    faces', which D does not scale (1.4 % of it at 1 cm, 6.5 % at 2 cm, with the layers GAP apart).  The mode's
    omega^2 is nearly a + b D_ratio: from two rigidities, then secant steps.  Raises if the faces' part alone is
    over the continuum's: then no rigidity gives the mode (a wider gap on a finer lattice)."""
    def w2(k):                                                  # the mode's omega^2 over the continuum's
        return 1 / S_lattice(n, lumped, D_ratio=k, gap=gap)
    k0, k1 = 1.0, 2.0
    f0, f1 = w2(k0) - 1, w2(k1) - 1
    a = f0 + 1 - (f1 - f0) * k0 / (k1 - k0)
    if not a < 1:
        raise ValueError(f"the lattice strip of {n} cells has no D*: its faces alone give {a:.3f} of the continuum's omega^2")
    for _ in range(12):
        k0, k1, f0 = k1, k1 - f1 * (k1 - k0) / (f1 - f0), f1
        f1 = w2(k1) - 1
        if abs(f1) < 1e-5:                                      # the stiffness, by differences, is good to 1e-6
            return float(k1)
    raise ValueError(f"D_lattice({n}): no convergence, {f1:.1e} off at {k1}")


def lattice_faces(n, lumped=False, gap=None):
    """The faces' share of the lattice strip's bending mode, omega^2 at D -> 0 over the continuum's: the mode's
    omega^2 is nearly a + b D_ratio, read at two rigidities."""
    w1, w2 = (1 / S_lattice(n, lumped, D_ratio=k, gap=gap) for k in (1.0, 2.0))
    return float(2 * w1 - w2)


def lattice_limit(n, D_ratio=None, lumped=False):
    """The largest stable step of `discrete` on the lattice strip, s: its bending is explicit, so 2 / w_max of the
    bending alone (elastic2d "bend") with the lattice's masses.  D_ratio: each layer's, D_lattice by default."""
    D_ratio = D_lattice(n, lumped) if D_ratio is None else D_ratio
    m, pts, q, _ = lattice_strip(n, D_ratio, lumped=lumped, integrator="Euler", elastic2d="bend")
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    dofs = q[q[:, 0, 2] >= 0].reshape(-1)
    K = linear.stiffness(m, d, dofs, eps=LATTICE_EPS)
    w2 = np.linalg.eigvalsh(K / np.sqrt(np.outer(m.body_mass[m.dof_bodyid[dofs]], m.body_mass[m.dof_bodyid[dofs]])))
    return float(2 / np.sqrt(w2[-1]))


if __name__ == "__main__":
    out = {}
    for kind in ("grid", "alternating", "unstructured"):
        for n in (5, 10, 20, 40, 80):
            s = S(kind, n)
            out[f"{kind}_n{n}"] = s
            print(kind, n, np.round(s, 5), flush=True)
    (C.RESULTS / "flow_mj").mkdir(parents=True, exist_ok=True)
    (C.RESULTS / "flow_mj" / "strip_S.json").write_text(json.dumps(out, indent=1))
    out = {}
    for n in (5, 10, 20):           # D* / D with equal masses and with lumped ones, the torsion's omega, the limit (s),
        k = D_lattice(n)
        _, torsion, overlap = S_lattice(n, full=True, D_ratio=k)
        out[f"n{n}"] = [k, D_lattice(n, lumped=True), torsion, lattice_limit(n, k), lattice_faces(n)]   # ..., the faces' share
        print("lattice", n, np.round(out[f"n{n}"], 5), "S at D", round(S_lattice(n), 5), "overlap", round(overlap, 5), flush=True)
    (C.RESULTS / "flow_mj" / "strip_S_lattice.json").write_text(json.dumps(out, indent=1))

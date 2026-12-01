"""libuipc's cloth, linearized about a flat sheet: the scheme's spatial part, with no time step.

libuipc 0.0.30's DiscreteShellBending (what Genesis's FEM.Cloth gets as `bending_stiffness`)
puts on every interior edge e the energy kappa (theta_e - theta_bar_e)^2 L0 / h_bar, with
h_bar = (A1 + A2) / (3 L0) (sym/discrete_shell_bending.inl:30, discrete_shell_bending_reference.h:
16-20), i.e. kappa * 3 L0^2 / (A1 + A2) * theta^2.  For small out-of-plane displacements w of a
flat sheet theta is linear in w, so the bending Hessian is constant.  The vertex masses are lumped
by area: a third of every triangle's mass (compute_vertex_volume.cpp:56-123, times the density in
finite_element_method.cu:743-776).

  python theory/genesis_ipc_linear.py      # cylinder factors, energy forms, the strip's discrete modes:
                                    # results/genesis_ipc/linear.json
"""

import sys
from pathlib import Path

import numpy as np
from scipy.linalg import eigh

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))          # exp5_cloth, for its packages

from theory import meshes  # noqa: E402


def dihedral(x0, x1, x2, x3):
    """libuipc's signed dihedral angle at the edge (x1, x2) (docs/specification/constitutions/
    discrete_shell_bending.md): n1 = (x1 - x0) x (x2 - x0), n2 = (x2 - x3) x (x1 - x3)."""
    n1 = np.cross(x1 - x0, x2 - x0)
    n2 = np.cross(x2 - x3, x1 - x3)
    c = np.einsum("...i,...i", n1, n2) / np.linalg.norm(n1, axis=-1) / np.linalg.norm(n2, axis=-1)
    th = np.arccos(np.clip(c, -1, 1))
    s = np.einsum("...i,...i", np.cross(n2, n1), x1 - x2)
    return np.where(s < 0, -th, th)


def hinges(tris):
    """(x0, x1, x2, x3) per interior edge: (x1, x2) the edge, x0 and x3 the opposite vertices."""
    owner = {}
    out = []
    for t in tris:
        for k in range(3):
            a, b, o = t[k], t[(k + 1) % 3], t[(k + 2) % 3]
            key = (min(a, b), max(a, b))
            if key in owner:
                o2, a2, b2 = owner.pop(key)
                out.append((o2, a2, b2, o))
            else:
                owner[key] = (o, a, b)
    return np.array(out)


def vertex_masses(pts, tris, rho_a):
    p = pts[tris]
    area = 0.5 * np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)
    m = np.zeros(len(pts))
    np.add.at(m, tris.ravel(), np.repeat(rho_a * area / 3, 3))
    return m


def bending_hessian(pts, tris, kappa, eps=1e-7):
    """The constant Hessian of the bending energy in the out-of-plane displacements w (n x n)."""
    H = hinges(tris)
    X = pts[H]                                       # (nh, 4, 3)
    L0 = np.linalg.norm(X[:, 2] - X[:, 1], axis=1)
    n1 = np.cross(X[:, 1] - X[:, 0], X[:, 2] - X[:, 0])
    n2 = np.cross(X[:, 2] - X[:, 3], X[:, 1] - X[:, 3])
    A = 0.5 * (np.linalg.norm(n1, axis=1) + np.linalg.norm(n2, axis=1))
    weight = kappa * 3 * L0**2 / A                   # E_e = weight * theta^2
    c = np.zeros((len(H), 4))
    for k in range(4):
        Xp, Xm = X.copy(), X.copy()
        Xp[:, k, 2] += eps
        Xm[:, k, 2] -= eps
        c[:, k] = (dihedral(*Xp.transpose(1, 0, 2)) - dihedral(*Xm.transpose(1, 0, 2))) / (2 * eps)
    K = np.zeros((len(pts), len(pts)))
    for e in range(len(H)):
        idx = H[e]
        K[np.ix_(idx, idx)] += 2 * weight[e] * np.outer(c[e], c[e])
    return K


def cylinder_factor(kind, n, phi_deg, D=1.0):
    """The bending energy of w = k s^2 / 2 (s along phi) on the unit square, kappa = D / 2, over
    Kirchhoff's D k^2 A / 2: the factor by which the mesh is stiffer than the plate."""
    pts, tris = meshes.make(kind, 1.0, 1.0, n, n)
    ph = np.radians(phi_deg)
    s = (pts[:, 0] - 0.5) * np.cos(ph) + (pts[:, 1] - 0.5) * np.sin(ph)
    w = 0.5 * s**2
    K = bending_hessian(pts, tris, D / 2)
    return 0.5 * w @ K @ w / (0.5 * D)


def modes(pts, tris, free, kappa, rho_a, k=3):
    """The lowest k out-of-plane modes of the free vertices: (omega, shapes in all vertices)."""
    K = bending_hessian(pts, tris, kappa)
    m = vertex_masses(pts, tris, rho_a)
    f = np.flatnonzero(free)
    w2, V = eigh(K[np.ix_(f, f)], np.diag(m[f]))
    shapes = np.zeros((len(pts), k))
    shapes[f] = V[:, :k]
    return np.sqrt(np.clip(w2[:k], 0, None)), shapes


def chain_modes(n_links, L, g, k=3, bottom_half=True, vectors=False):
    """A hanging chain of n_links equal links, top fixed, its row masses lumped as libuipc lumps a
    sheet (a half row at the bottom; the top row is fixed): the lowest k frequencies (and, with
    vectors, the mode shapes on rows 0 (bottom) .. n_links - 1, the top row n_links being fixed)."""
    a = L / n_links
    m = np.ones(n_links)              # rows 0 (bottom) .. n_links - 1; row n_links is the clamp
    if bottom_half:
        m[0] = 0.5
    below = np.cumsum(m)              # mass at and below row j, per unit row mass
    T = g * below                     # tension in the link above row j, per unit row mass
    Kc = np.zeros((n_links, n_links))
    for j in range(n_links):          # link j joins row j and row j + 1
        t = T[j] / a
        Kc[j, j] += t
        if j + 1 < n_links:
            Kc[j + 1, j + 1] += t
            Kc[j, j + 1] -= t
            Kc[j + 1, j] -= t
    w2, V = eigh(Kc, np.diag(m))
    if vectors:
        return np.sqrt(w2[:k]), V[:, :k]
    return np.sqrt(w2[:k])


FIELDS = [(1, 0, 0), (0, 0, 1), (0, 1, 0), (1, 0, 1), (1, 1, 0), (0, 1, 1)]


def energy_form(kind, n):
    """q of the bending energy per area for w = (a x^2 + 2 b x y + c y^2) / 2, in units of D / 2 with
    kappa = D / 2: Q = q . (a^2, c^2, b^2, a c, a b, b c), as bend_form.py does for MuJoCo.
    Kirchhoff's plate is (1, 1, 2 (1 - nu), 2 nu, 0, 0).  The field is imposed at every vertex
    (no relaxation of the mesh-scale part)."""
    pts, tris = meshes.make(kind, 1.0, 1.0, n, n)
    K = bending_hessian(pts, tris, 0.5)
    x, y = pts[:, 0] - 0.5, pts[:, 1] - 0.5
    e = []
    for a, b, c in FIELDS:
        w = 0.5 * (a * x * x + 2 * b * x * y + c * y * y)
        e.append(w @ K @ w)
    A = np.array([[a * a, c * c, b * b, a * c, a * b, b * c] for a, b, c in FIELDS], float)
    return np.linalg.solve(A, e)


if __name__ == "__main__":
    import json
    from engines import strip
    from theory import common as C
    from theory import plate_ritz
    out = {"cylinder_factor": {}, "energy_form": {}, "strip_linear": {}}
    phis = [0, 22.5, 45, 67.5, 90, 135]
    for kind in meshes.MESHES:
        for n in (16, 32, 64):
            r = [cylinder_factor(kind, n, p) for p in phis]
            out["cylinder_factor"][f"{kind} n {n}"] = dict(zip(map(str, phis), r))
            print(f"{kind:12s} n {n:3d}  " + "  ".join(f"{p:5.1f}:{x:6.3f}" for p, x in zip(phis, r)), flush=True)
    beam = strip.BETA_L[0] ** 2 / strip.L ** 2
    for kind in meshes.MESHES:
        q = 2 * energy_form(kind, 64) - energy_form(kind, 32)      # Richardson, first order in 1/n
        w = plate_ritz.modes(strip.L, strip.W, q=q, k=4) / beam
        out["energy_form"][kind] = dict(q=q.tolist(), ritz_strip_omega_over_beam=w.tolist(),
                                        ritz_S_D=float(w[0] ** 2))
        print(f"{kind:12s} q (a^2, c^2, b^2, ac, ab, bc) = {np.round(q, 3)}; the strip as a plate with this form: "
              f"omega_1 / beam {w[0]:.4f} (S_D {w[0] ** 2:.4f}), omega_2 / beam {w[1]:.4f}")
    w0 = [strip.omega_continuum(i) for i in range(2)]
    for kind in meshes.MESHES:
        for n in (5, 10, 20, 40):
            pts, tris, dx = strip.mesh(kind, n)
            free = pts[:, 0] > 1e-12
            w, _ = modes(pts, tris, free, C.D0 / 2, C.RHO_A)
            out["strip_linear"][f"{kind} dx {dx:g}"] = dict(S_D=float((w[0] / w0[0]) ** 2), omega_ratio=(w[:3] / w0[0]).tolist())
            print(f"strip {kind:12s} dx {dx * 100:5.2f} cm: S_D {(w[0] / w0[0]) ** 2:.5f}")
    path = C.RESULTS / "genesis_ipc" / "linear.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1))

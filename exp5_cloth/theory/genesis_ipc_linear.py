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
  python theory/genesis_ipc_linear.py edges   # kappa by edge: the energy forms, the strip's bending and torsion,
                                    # results/genesis_ipc/edge_kappa.json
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


def hinge_beta(X):
    """beta of each hinge X (nh, 4, 3), flat: how much of the curvature along its edge the hinge angle picks up.
    For a quadratic field w = (k_nn s^2 + 2 k_nt s t + k_tt t^2) / 2 (t along the edge, s across it) the P1
    interpolant's dihedral angle is (h0 + h3) / 2 (k_nn - beta k_tt) + (t0 - t3) k_nt, h the heights of the opposite
    vertices over the edge and t their feet along it, beta = (p0 / h0 + p3 / h3) / (h0 + h3), p = t (L - t).  The
    right triangles of the structured meshes: 0 on the axis edges, whose opposite vertices stand over an end, and 1
    on the diagonals, whose stand over the middle (there the angle sees k_nn - k_tt, the twist alone); equilateral
    triangles 1/3."""
    e = X[:, 2] - X[:, 1]
    L = np.linalg.norm(e, axis=1)
    t_hat = e / L[:, None]
    out = 0.0
    hs = []
    for o in (0, 3):
        d = X[:, o] - X[:, 1]
        t = np.einsum("ij,ij->i", d, t_hat)
        h = np.linalg.norm(d - t[:, None] * t_hat, axis=1)
        out = out + t * (L - t) / h
        hs.append(h)
    return out / (hs[0] + hs[1])


EDGES = ("uniform", "beta")


def hinge_kappa(X, kappa, edges="uniform"):
    """kappa of each hinge X (nh, 4, 3): an array, as given; "uniform", Genesis's one kappa on every edge; "beta", kappa / (1 + beta)
    (hinge_beta): on the grid and alternating meshes kappa on the axis edges and kappa / 2 on the diagonals, where
    the hinge energy of a uniform curvature is Kirchhoff's at nu = 0; on near-equilateral triangles about 3 kappa / 4
    everywhere, which a kappa* absorbs."""
    if not isinstance(edges, str):                   # kappa already given per hinge
        return np.asarray(edges, float)
    if edges == "uniform":
        return np.full(len(X), float(kappa))
    if edges == "beta":
        return kappa / (1 + hinge_beta(X))
    raise ValueError(edges)


def bending_hessian(pts, tris, kappa, eps=1e-7, edges="uniform"):
    """The constant Hessian of the bending energy in the out-of-plane displacements w (n x n); kappa per hinge by
    `edges` (hinge_kappa)."""
    H = hinges(tris)
    X = pts[H]                                       # (nh, 4, 3)
    L0 = np.linalg.norm(X[:, 2] - X[:, 1], axis=1)
    n1 = np.cross(X[:, 1] - X[:, 0], X[:, 2] - X[:, 0])
    n2 = np.cross(X[:, 2] - X[:, 3], X[:, 1] - X[:, 3])
    A = 0.5 * (np.linalg.norm(n1, axis=1) + np.linalg.norm(n2, axis=1))
    weight = hinge_kappa(X, kappa, edges) * 3 * L0**2 / A      # E_e = weight * theta^2
    c = hinge_gradients(X)
    K = np.zeros((len(pts), len(pts)))
    block = 2 * weight[:, None, None] * c[:, :, None] * c[:, None, :]
    np.add.at(K, (H[:, :, None], H[:, None, :]), block)
    return K


def hinge_gradients(X, eps=None):
    """d theta / d w of each hinge X (nh, 4, 3), flat in the plane z = 0, in the out-of-plane displacements of its four
    vertices: the jump of the P1 interpolant's slope across the edge, (grad w on the side of x3 - grad w on the side of
    x0) . m, m the unit normal to the edge in the plane, pointing to x3.  That is the dihedral angle to first order
    (its sign aside, which the energy theta^2 does not see).  Exact: the rows sum to zero and a linear w gives zero, so
    a translation and both rotations out of the plane are in the Hessian's null space.  (Until 2026-12-06 this was a
    central difference of `dihedral`, whose arccos near theta = 0 kept only about half the digits: on a 48-cell
    unstructured unit square a uniform w had w K w = 0.495; eps is accepted and ignored.)"""
    P = X[:, :, :2]

    def grads(a, b, c):
        """The gradients of the three P1 hat functions of the triangle (a, b, c): (nh, 3, 2)."""
        M = np.stack([np.concatenate([q, np.ones((len(q), 1))], 1) for q in (a, b, c)], 1)    # rows (x, y, 1)
        inv = np.linalg.inv(M)                                                              # columns: the hats
        return inv[:, :2, :].transpose(0, 2, 1)
    t = P[:, 2] - P[:, 1]
    m = np.stack([-t[:, 1], t[:, 0]], 1) / np.linalg.norm(t, axis=1)[:, None]
    m *= np.sign(np.einsum("ij,ij->i", P[:, 3] - P[:, 1], m))[:, None]
    g1 = grads(P[:, 0], P[:, 1], P[:, 2])          # the side of x0: vertices 0, 1, 2
    g2 = grads(P[:, 3], P[:, 1], P[:, 2])          # the side of x3: vertices 3, 1, 2
    s1 = np.einsum("hkj,hj->hk", g1, m)
    s2 = np.einsum("hkj,hj->hk", g2, m)
    c = np.zeros((len(X), 4))
    c[:, [0, 1, 2]] -= s1
    c[:, [3, 1, 2]] += s2
    return c


def cylinder_factor(kind, n, phi_deg, D=1.0, edges="uniform"):
    """The bending energy of w = k s^2 / 2 (s along phi) on the unit square, kappa = D / 2, over
    Kirchhoff's D k^2 A / 2: the factor by which the mesh is stiffer than the plate."""
    pts, tris = meshes.make(kind, 1.0, 1.0, n, n)
    ph = np.radians(phi_deg)
    s = (pts[:, 0] - 0.5) * np.cos(ph) + (pts[:, 1] - 0.5) * np.sin(ph)
    w = 0.5 * s**2
    K = bending_hessian(pts, tris, D / 2, edges=edges)
    return 0.5 * w @ K @ w / (0.5 * D)


def lowest(K, m, k):
    """The lowest k eigenpairs of K v = w2 diag(m) v: (w2, V), V mass-normalized (as eigh(K, diag(m)) gives them)."""
    r = 1 / np.sqrt(m)
    w2, U = eigh(r[:, None] * K * r[None, :], subset_by_index=[0, k - 1])
    return w2, r[:, None] * U


def modes(pts, tris, free, kappa, rho_a, k=3, edges="uniform"):
    """The lowest k out-of-plane modes of the free vertices: (omega, shapes in all vertices)."""
    K = bending_hessian(pts, tris, kappa, edges=edges)
    m = vertex_masses(pts, tris, rho_a)
    f = np.flatnonzero(free)
    w2, V = lowest(K[np.ix_(f, f)], m[f], k)
    shapes = np.zeros((len(pts), k))
    shapes[f] = V
    return np.sqrt(np.clip(w2, 0, None)), shapes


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


def energy_form(kind, n, edges="uniform", relax=False):
    """q of the bending energy per area for w = (a x^2 + 2 b x y + c y^2) / 2, in units of D / 2 with
    kappa = D / 2: Q = q . (a^2, c^2, b^2, a c, a b, b c), as bend_form.py does for MuJoCo.
    Kirchhoff's plate is (1, 1, 2 (1 - nu), 2 nu, 0, 0).  The field is imposed at every vertex (no
    relaxation of the mesh-scale part), or, relax, only within 1.5 cells of the square's edge: the inner
    vertices take the energy's minimum, the mesh's own response to the curvature, as a sheet's interior bends."""
    pts, tris = meshes.make(kind, 1.0, 1.0, n, n)
    K = bending_hessian(pts, tris, 0.5, edges=edges)
    x, y = pts[:, 0] - 0.5, pts[:, 1] - 0.5
    inner = np.flatnonzero(np.minimum(0.5 - np.abs(x), 0.5 - np.abs(y)) > 1.5 / n)
    e = []
    for a, b, c in FIELDS:
        w = 0.5 * (a * x * x + 2 * b * x * y + c * y * y)
        if relax:
            rest = np.setdiff1d(np.arange(len(pts)), inner)
            w[inner] = -np.linalg.solve(K[np.ix_(inner, inner)], K[np.ix_(inner, rest)] @ w[rest])
        e.append(w @ K @ w)
    A = np.array([[a * a, c * c, b * b, a * c, a * b, b * c] for a, b, c in FIELDS], float)
    return np.linalg.solve(A, e)


def form_ratios(q):
    """Of an energy form q (energy_form): the bending at 45 degrees over that along x, and the twist w = b x y over
    the bending w = a x^2 / 2, each relative to Kirchhoff's plate at nu = 0 (both 1 there); and nu_eff = q_ac / 2 q_aa,
    the Poisson's ratio of the plate with the same (a^2, c^2, a c) terms."""
    Q = lambda a, b, c: q @ np.array([a * a, c * c, b * b, a * c, a * b, b * c])        # noqa: E731
    return dict(bend45_over_bend0=float(Q(0.5, 0.5, 0.5) / Q(1, 0, 0)), twist_over_bend=float(Q(0, 1, 0) / Q(1, 0, 0) / 2),
                nu_eff=float(q[3] / (2 * q[0])))


def bend_twist(K, m, pts, free, width, k=6):
    """The first bending and first torsion modes of a clamped strip (free vertices `free`, its width along y): the
    modes of K w = omega^2 M w closest in shape to the cantilever's (strip.phi) and to x (y - width / 2).
    (omega_bending, omega_torsion)."""
    from engines import strip
    f = np.flatnonzero(free)
    w2, V = lowest(K[np.ix_(f, f)], m[f], k)
    w = np.sqrt(np.clip(w2, 0, None))
    x, y, mf = pts[f, 0], pts[f, 1], m[f]

    def pick(u):
        return int(np.argmax(np.abs(V.T @ (mf * u)) / np.sqrt(np.sum(mf * u * u) * np.sum(mf[:, None] * V * V, 0))))
    return float(w[pick(strip.phi(x, 0))]), float(w[pick(x * (y - width / 2))])


def strip_twist(kind, n, edges="uniform", width=None, diagonal=None):
    """The pilot's strip (strip.L, clamped over one cell) of n cells along L and `width` across (strip.W by default):
    S_D = (omega_mesh / omega_continuum)^2 of its first bending mode at kappa = D/2, and its first torsion's stiffness
    relative to the continuum's once kappa is set to give the bending mode the continuum's frequency:
    (omega_t / omega_b)^2 of the mesh over the plate's (plate_ritz, nu = 0).  diagonal: in place of `edges`, kappa on
    the axis edges and `diagonal` times it on the diagonals (beta > 1/2) of a structured mesh."""
    from engines import strip
    from theory import common as C
    from theory import plate_ritz
    width = strip.W if width is None else width
    dx = strip.L / n
    pts, tris = meshes.make(kind, strip.L + dx, width, n + 1, max(1, int(round(width / dx))))
    pts = pts.copy()
    pts[:, 0] -= dx
    if diagonal is not None:
        X = pts[hinges(tris)]
        edges = C.D0 / 2 * np.where(hinge_beta(X) > 0.5, diagonal, 1.0)
    K = bending_hessian(pts, tris, C.D0 / 2, edges=edges)
    wb, wt = bend_twist(K, vertex_masses(pts, tris, C.RHO_A), pts, pts[:, 0] > 1e-12, width)
    wc = plate_ritz.modes(strip.L, width, nu=0.0, k=4)
    # the plate's torsion: its second mode on the strips here (5.98 times the first at 4 cm, 2.39 at 12 cm; at 2 cm the
    # second bending, 6.27, comes first, so narrower strips are not asked)
    assert width >= 0.04 - 1e-12
    beam = strip.omega_continuum(0)
    return dict(dx=dx, width=width, S_D=float((wb / beam) ** 2), kappa_star=float((beam / wb) ** 2),
                twist=float((wt / wb) ** 2 / (wc[1] / wc[0]) ** 2), plate_twist_over_bend=float(wc[1] / wc[0]))


def edge_study():
    """kappa by edge, against Genesis's one kappa: results/genesis_ipc/edge_kappa.json (the sections there already are
    kept)."""
    import json
    from theory import common as C
    path = C.RESULTS / "genesis_ipc" / "edge_kappa.json"
    if path.exists():
        out = json.loads(path.read_text())
        for key, f in (("diagonal_form", diagonal_forms), ("diagonal_share", diagonal_share),
                       ("torsion_match", torsion_match)):
            if key not in out:
                out[key] = f()
                path.write_text(json.dumps(out, indent=1))
        return
    out = {"energy_form": {}, "strip": {}, "width": {}, "diagonal_scan": {}, "diagonal_form": diagonal_forms(),
           "diagonal_share": diagonal_share(), "torsion_match": torsion_match()}
    for kind in meshes.MESHES:
        for edges in EDGES:
            for relax in (False, True):
                q = 2 * energy_form(kind, 48, edges, relax) - energy_form(kind, 24, edges, relax)   # Richardson in 1/n
                key = f"{kind} {edges}" + (" relaxed" if relax else " imposed")
                out["energy_form"][key] = dict(q=q.tolist(), **form_ratios(q))
                print(key, np.round(q, 3), form_ratios(q), flush=True)
    for kind in meshes.MESHES:
        for edges in EDGES:
            for n in (5, 10, 20, 40):
                r = strip_twist(kind, n, edges)
                out["strip"][f"{kind} {edges} dx {r['dx']:g}"] = r
                print("strip", kind, edges, r, flush=True)
    for width in (0.04, 0.08, 0.12):
        for edges in EDGES:
            r = strip_twist("alternating", 20, edges, width=width)
            out["width"][f"alternating {edges} dx 0.005 width {width:g}"] = r
            print("width", edges, r, flush=True)
    for diagonal in (0.3, 0.35, 0.4, 0.45, 0.5, 0.6, 0.8, 1.0):
        r = strip_twist("alternating", 20, diagonal=diagonal)
        out["diagonal_scan"][f"alternating dx 0.005 diagonal {diagonal:g}"] = r
        print("diagonal", diagonal, r, flush=True)
    path.write_text(json.dumps(out, indent=1))


def torsion_match(n=20):
    """The diagonals' factor at which the strip's first torsion is the plate's (n cells, 5 mm), and the alternating
    mesh's relaxed form at it: a weighting can meet that mode, at the price of the bending's isotropy."""
    from scipy.optimize import brentq
    f = brentq(lambda f: strip_twist("alternating", n, diagonal=f)["twist"] - 1, 0.25, 0.4, xtol=1e-6)
    qs = []
    for m in (24, 48):
        pts, tris = meshes.make("alternating", 1.0, 1.0, m, m)
        qs.append(energy_form("alternating", m, edges=0.5 * np.where(hinge_beta(pts[hinges(tris)]) > 0.5, f, 1.0),
                              relax=True))
    q = 2 * qs[1] - qs[0]
    out = dict(diagonal=float(f), strip=strip_twist("alternating", n, diagonal=f), relaxed_form=q.tolist(), **form_ratios(q))
    print("torsion match", out, flush=True)
    return out


def diagonal_share():
    """The share of the strip's first bending mode's energy on the diagonals (hinges of beta > 1/2), the alternating
    mesh at one kappa, at 20, 10, 5, 2.5 mm: one kappa fitted to this mode is not the axis edges' alone."""
    from engines import strip
    from theory import common as C
    out = {}
    for n in (5, 10, 20, 40):
        pts, tris, dx = strip.mesh("alternating", n)
        free = pts[:, 0] > 1e-12
        _, V = modes(pts, tris, free, C.D0 / 2, C.RHO_A, k=1)
        H = hinges(tris)
        X = pts[H]
        L0 = np.linalg.norm(X[:, 2] - X[:, 1], axis=1)
        A = 0.5 * (np.linalg.norm(np.cross(X[:, 1] - X[:, 0], X[:, 2] - X[:, 0]), axis=1)
                   + np.linalg.norm(np.cross(X[:, 2] - X[:, 3], X[:, 1] - X[:, 3]), axis=1))
        e = 3 * L0**2 / A * np.einsum("hk,hk->h", hinge_gradients(X), V[H, 0]) ** 2
        out[f"dx {dx:g}"] = float(e[hinge_beta(X) > 0.5].sum() / e.sum())
        print("diagonal share", dx, out[f"dx {dx:g}"], flush=True)
    return out


def diagonal_forms():
    """The alternating mesh's relaxed energy form with the diagonals' kappa a factor of the axis edges': the energy of
    the three curvatures that Kirchhoff's plate at nu = 0 holds equal, in units of D/2 at kappa = D/2: the mean
    curvature (a = c = 1), the saddle along the axes (a = -c = 1) and the saddle at 45 degrees (b = 1).  The axis edges'
    hinges each bend about one of their ends, a checkerboard in the vertices, so a checkerboard displacement relaxes the
    mean curvature against the diagonals alone: 6 - 3 / (1/2 + factor), never the saddles' 6."""
    out = {}
    for factor in (0.25, 0.5, 1.0, 2.0, 4.0):
        qs = []
        for n in (24, 48):
            pts, tris = meshes.make("alternating", 1.0, 1.0, n, n)
            per_hinge = 0.5 * np.where(hinge_beta(pts[hinges(tris)]) > 0.5, factor, 1.0)
            qs.append(energy_form("alternating", n, edges=per_hinge, relax=True))
        q = 2 * qs[1] - qs[0]
        out[f"diagonal {factor:g}"] = dict(q=q.tolist(), mean_curvature=float(q[0] + q[1] + q[3]),
                                           saddle_axes=float(q[0] + q[1] - q[3]), saddle_45=float(q[2]))
        print("diagonal", factor, out[f"diagonal {factor:g}"], flush=True)
    return out


if __name__ == "__main__" and sys.argv[1:] == ["edges"]:
    edge_study()
elif __name__ == "__main__":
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

"""Garcia-Camacho et al.'s elasticity test as a linear membrane: what membrane stiffness Y a measured elongation means.

The test (Garcia-Camacho et al. 2024, Fig. 2 and the project page's "ELASTICITY"; the thesis of 2025, section 5.2):
on a rectangle the three lines of Fig. 2 run along a short edge from corner to corner, along a long edge from corner to
corner, and along the diagonal; a clamp on one end of a line, a luggage scale on the clamp, the other end held at the
ruler's 0; pull until the scale reads 0.5 kg; elasticity = (l_f - l_i) / l_i.  The Household Cloth Object Set's own
numbers (RA-L 2022 Table II, "% of elasticity under tension"; the thesis Table 4.1) predate that protocol and give no
load: their stiffness here is an estimate at an assumed 4.905 N.

Model: the flat cloth, a linear membrane (isotropic of stiffness Y = E t, plane stress, or orthotropic), P1 triangles
on the alternating mesh; each clamp a rigid jaw of width w at a corner of the line, across the pull (on the diagonal a
chord across the corner), one fixed, the other pulled with F along the line.  Then the elongation is eps = g F / Y, g in 1/m (a strip of width W pulled at its whole
ends has g = 1/W; corner clamps give more, as the load spreads from them).  So the Y a measured eps means is
Y = g F / eps: an effective secant stiffness under one load, at elongations up to 23 %, not a small-strain modulus.
The clamps' width is not reported: g is given for w of 2, 4 and 8 cm.

  python theory/pull_test.py        # g for the cloths of README.zh.md's "真实布料", results/real_cloth/pull_test.json
"""

import json
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))          # exp5_cloth, for its packages

from theory import common as C  # noqa: E402
from theory import meshes  # noqa: E402

F_PULL = 0.5 * C.G          # N, the luggage scale's 0.5 kg
DX = 2.5e-3                 # m: the mesh of main()'s table (convergence: main prints g at 5 and 2.5 mm)
DX_ORTHO = 5e-3             # m: the parameters' (theory/real_cloth.py), for speed
LINES = ("short", "long", "diagonal")


def stiffness(pts, tris, Y=1.0, nu=0.0, Dm=None):
    """The plane-stress stiffness matrix of P1 triangles, membrane stiffness Y (N/m), Poisson's ratio nu; or any
    constitutive matrix Dm (3 x 3, Voigt with the engineering shear strain)."""
    if Dm is None:
        Dm = Y / (1 - nu ** 2) * np.array([[1, nu, 0], [nu, 1, 0], [0, 0, (1 - nu) / 2]])
    rows, cols, vals = [], [], []
    for t in tris:
        p = pts[t, :2]
        A = 0.5 * ((p[1, 0] - p[0, 0]) * (p[2, 1] - p[0, 1]) - (p[2, 0] - p[0, 0]) * (p[1, 1] - p[0, 1]))
        b = np.array([p[1, 1] - p[2, 1], p[2, 1] - p[0, 1], p[0, 1] - p[1, 1]]) / (2 * A)
        c = np.array([p[2, 0] - p[1, 0], p[0, 0] - p[2, 0], p[1, 0] - p[0, 0]]) / (2 * A)
        B = np.zeros((3, 6))
        B[0, 0::2], B[1, 1::2], B[2, 0::2], B[2, 1::2] = b, c, c, b
        ke = abs(A) * B.T @ Dm @ B
        dofs = np.ravel([[2 * i, 2 * i + 1] for i in t])
        rows.append(np.repeat(dofs, 6))
        cols.append(np.tile(dofs, 6))
        vals.append(ke.ravel())
    n = 2 * len(pts)
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))


def compliance(a, b, line, w, dx=5e-3, nu=0.0, Dm=None):
    """g (1/m): the elongation along `line` of an a x b cloth (a the short edge, along x), Y = 1, F = 1, between two
    rigid clamps at the line's corners, each a jaw of width w across the pull: "short" from (0, 0) to (a, 0), the jaws
    on the long edges from the corner to w; "long" from (0, 0) to (0, b), on the short edges; "diagonal" from (0, 0)
    to (a, b), the jaw a chord of length w across the corner (Fig. 2's lines 1, 2, 3).  With Dm (x along a) the
    elongation per newton."""
    nx, ny = int(round(a / dx)), int(round(b / dx))
    pts, tris = meshes.make("alternating", a, b, nx, ny)
    x, y = pts[:, 0], pts[:, 1]
    tol = 1e-9
    edge = (np.abs(x) < tol) | (np.abs(y) < tol) | (np.abs(x - a) < tol) | (np.abs(y - b) < tol)
    end = {"short": (a, 0.0), "long": (0.0, b), "diagonal": (a, b)}[line]
    L = float(np.hypot(*end))
    e = np.array(end) / L
    if line == "short":               # the jaws across the pull: on the long edges, w from the corners
        fixed = (np.abs(x) < tol) & (y <= w + tol)
        pulled = (np.abs(x - a) < tol) & (y <= w + tol)
    elif line == "long":
        fixed = (np.abs(y) < tol) & (x <= w + tol)
        pulled = (np.abs(y - b) < tol) & (x <= w + tol)
    else:                             # the jaw a chord of length w across the corner: w / sqrt 2 along each edge
        fixed = edge & (np.abs(x) + np.abs(y) <= w / np.sqrt(2) + tol)
        pulled = edge & (np.abs(x - a) + np.abs(y - b) <= w / np.sqrt(2) + tol)
    assert fixed.sum() >= 2 and pulled.sum() >= 2, "a clamp narrower than two vertices"
    K = stiffness(pts, tris, 1.0, nu, Dm)
    n = len(pts)
    # unknowns: the free vertices' (x, y) and the pulled clamp's one (x, y)
    idx = -np.ones(2 * n, int)
    free = ~(fixed | pulled)
    idx[np.ravel([[2 * i, 2 * i + 1] for i in np.flatnonzero(free)])] = np.arange(2 * free.sum())
    m = 2 * free.sum()
    for i in np.flatnonzero(pulled):
        idx[2 * i], idx[2 * i + 1] = m, m + 1
    keep = idx >= 0
    P = sp.csr_matrix((np.ones(keep.sum()), (np.flatnonzero(keep), idx[keep])), shape=(2 * n, m + 2))
    Kr = (P.T @ K @ P).tocsc()
    f = np.zeros(m + 2)
    f[m:] = e
    u = spsolve(Kr, f)
    return float(u[m:] @ e / L)


def orthotropic(a, b, eps, w=0.04, dx=DX_ORTHO, F=F_PULL):
    """An orthotropic membrane (nu = 0) that meets the three elongations eps = (short, long, diagonal) under F with
    clamps of width w: Y_a (along the short edge), Y_b (along the long edge) and the in-plane shear stiffness G (N/m),
    by fixed-point steps (Y_a, Y_b scaled by the short and long lines' misfit, G by bisection in log G on the
    diagonal).  G is None if even a shear stiffness ten times the larger Y leaves the diagonal longer than measured, or
    if the steps do not settle (the three lines then admit no such membrane)."""
    from scipy.optimize import brentq
    es, el, ed = eps

    def strain(line, Ya, Yb, G):
        return F * compliance(a, b, line, w, dx, Dm=np.diag([Ya, Yb, G]))
    Ya, Yb = F * compliance(a, b, "short", w, dx) / es, F * compliance(a, b, "long", w, dx) / el
    G, settled = None, False
    for _ in range(12):                     # the shear enters the edges' pulls: iterate
        lo, hi = np.log(1e-3 * min(Ya, Yb)), np.log(10 * max(Ya, Yb))
        if strain("diagonal", Ya, Yb, np.exp(hi)) > ed:
            G = None
            break
        G = float(np.exp(brentq(lambda lg: strain("diagonal", Ya, Yb, np.exp(lg)) - ed, lo, hi, xtol=1e-3)))
        ss, sl = strain("short", Ya, Yb, G), strain("long", Ya, Yb, G)
        Ya, Yb = Ya * ss / es, Yb * sl / el
        if abs(ss / es - 1) < 1e-3 and abs(sl / el - 1) < 1e-3:
            settled = True
            break
    if not settled:
        G = None
    return dict(Y_a=float(Ya), Y_b=float(Yb), G=G, G_isotropic=float((Ya + Yb) / 4), w=w, dx=dx, settled=settled)


def main():
    """g of the three lines for each cloth size, clamps 2, 4, 8 cm, on 5 and 2.5 mm cells (the convergence)."""
    out = {}
    # (a, b): the HCOS rags unfolded (0.5 x 0.7 m, Table II), the small towel, the napkins; Coltraro's A3 and A2
    for name, (a, b) in {"hcos_rag": (0.5, 0.7), "hcos_towel": (0.3, 0.5), "hcos_napkin": (0.5, 0.5),
                         "a3": (0.297, 0.42), "a2": (0.42, 0.594)}.items():
        rows = {}
        for line in LINES:
            rows[line] = {f"{w * 100:g} cm": {f"{d * 1e3:g} mm": compliance(a, b, line, w, dx=d) for d in (5e-3, DX)}
                          for w in (0.02, 0.04, 0.08)}
            print(name, line, rows[line], flush=True)
        out[name] = dict(a=a, b=b, g_per_m=rows, strip_g={"short": 1 / b, "long": 1 / a})
    p = C.RESULTS / "real_cloth" / "pull_test.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

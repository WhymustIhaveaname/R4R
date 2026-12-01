"""The continuum's modes of a clamped-free strip as a Kirchhoff plate, by Ritz.

The strip [0, L] x [0, W] is clamped at x = 0 and free on its other three edges.  Energy
U = D/2 int [(w_xx + w_yy)^2 - 2 (1 - nu) (w_xx w_yy - w_xy^2)], kinetic rho_A/2 int w_t^2.
With nu = 0 the first mode is the beam's.  MuJoCo's cotangent bending keeps only the first
term, (laplacian w)^2: the plate with nu = 1.  Basis w = x^2 P_i(x') P_j(y'), Legendre in the
scaled coordinates, integrated by Gauss-Legendre quadrature.
"""

import numpy as np
from numpy.polynomial import legendre as leg
from scipy.linalg import eigh


def modes(L, W, nu=None, D=1.0, rho_a=1.0, order=(14, 10), k=4, nq=40, q=None):
    """q: the energy form of bend_form.py, (a^2, c^2, b^2, a c, a b, b c); default Kirchhoff's."""
    if q is None:
        q = (1, 1, 2 * (1 - nu), 2 * nu, 0, 0)
    nx, ny = order
    gx, wx = leg.leggauss(nq)
    xs, ws_x = (gx + 1) * L / 2, wx * L / 2
    ys, ws_y = (gx + 1) * W / 2, wx * W / 2

    def basis_1d(n, s, half):
        """P_i(s') and its first two derivatives in s, s' = s / half - 1."""
        sp = s / half - 1
        out = []
        for i in range(n):
            c = np.zeros(i + 1); c[i] = 1
            p = leg.legval(sp, c)
            dp = leg.legval(sp, leg.legder(c)) / half
            ddp = leg.legval(sp, leg.legder(c, 2)) / half**2
            out.append((p, dp, ddp))
        return out

    bx = basis_1d(nx, xs, L / 2)
    by = basis_1d(ny, ys, W / 2)
    # x-factor x^2 P(x): value, d/dx, d2/dx2
    fx = []
    for p, dp, ddp in bx:
        fx.append((xs**2 * p, 2 * xs * p + xs**2 * dp, 2 * p + 4 * xs * dp + xs**2 * ddp))
    n = nx * ny
    Wv = np.zeros((n, nq, nq)); Wxx = np.zeros_like(Wv); Wyy = np.zeros_like(Wv); Wxy = np.zeros_like(Wv)
    idx = 0
    for i in range(nx):
        for j in range(ny):
            X, X1, X2 = fx[i]
            Y, Y1, Y2 = by[j]
            Wv[idx] = np.outer(X, Y)
            Wxx[idx] = np.outer(X2, Y)
            Wyy[idx] = np.outer(X, Y2)
            Wxy[idx] = np.outer(X1, Y1)
            idx += 1
    w2d = np.outer(ws_x, ws_y)

    def gram(A, B):
        return np.einsum("aij,bij,ij->ab", A, B, w2d)

    sym = lambda A, B: 0.5 * (gram(A, B) + gram(B, A))
    K = D * (q[0] * gram(Wxx, Wxx) + q[1] * gram(Wyy, Wyy) + q[2] * gram(Wxy, Wxy)
             + q[3] * sym(Wxx, Wyy) + q[4] * sym(Wxx, Wxy) + q[5] * sym(Wxy, Wyy))
    M = rho_a * gram(Wv, Wv)
    w2, V = eigh(0.5 * (K + K.T), 0.5 * (M + M.T))
    return np.sqrt(w2[:k])


if __name__ == "__main__":
    L = 0.1
    beam = 1.8751040687119611**2 / L**2
    for W in (0.02, 0.04, 0.1):
        for nu in (0.0, 0.3, 1 / 3):
            for order in ((10, 6), (14, 10)):
                w = modes(L, W, nu=nu, order=order)
                print(f"W/L {W / L:.1f} nu {nu}: order {order} omega_1 / beam {w[0] / beam:.5f}")

"""Genesis 1.5.0's PBD cloth, from its source, and its step about the flat (strip) or hanging (sheet) state.

Source (site-packages/genesis, 1.5.0):
  - materials/PBD/cloth.py:39-46: rho (kg/m^2) 4.0, stretch_compliance 1e-7, bending_compliance 1e-5, stretch_relaxation
    0.3, bending_relaxation 0.1, air_resistance 1e-3 by default.
  - entities/pbd_entity.py:189: the input mesh is remeshed by pymeshlab's isotropic explicit remeshing to the target
    edge length particle_size (engine/mesh.py:247-276).  pbd_entity.py:270,279: every particle has the mass
    rho * (area of the input mesh) / N, boundary and corner particles alike.  :277: one stretch constraint per mesh edge;
    :282-285: one bending constraint per pair of adjacent faces (trimesh face_adjacency), (edge v0 v1, wings v2 v3).
  - solvers/pbd_solver.py:419-436, one substep: kernel_apply_external_force (:574-596: v += g h, then for cloth
    v -= air_resistance |v| v h / m, then x += v h), the stretch sweeps, the bending sweeps, the particle collisions,
    v = (x - x_start) / h (:970-978).  PBDOptions (options/solvers.py:956-957): 4 stretch sweeps, 1 bending sweep.
  - stretch, :600-617: dp = -r C / (w1 + w2 + alpha / h^2) n / |n|, C = |n| - l, added to x1 with w1 and to x2 with
    -w2; every sweep accumulates over all edges and then applies (Jacobi, func_apply_topology_dpos :710-717).  No
    multiplier is kept between sweeps or substeps.
  - bending, :621-666: Mueller's dihedral constraint C = acos(n1 . n2) - pi (flat at rest whatever the input shape),
    with the gradients q_k of d = n1 . n2 and the update dp_k = -w_k sqrt(1 - d^2) C q_k r / (sum_j w_j |q_j|^2 +
    alpha / h^2).  Again no multiplier.
  - collision, :759-787: two particles closer than particle_size whose rest distance is larger are pushed apart, with
    friction.  Rigid bodies push particles out along their SDF without friction (legacy coupler).

Two consequences for the bending.
  1. sum w |q|^2 = sin^2(psi) S, psi the dihedral angle away from flat, S = sum w |grad psi|^2.  So
       dp_k = -r w_k psi grad_k psi * sin^2 psi / (sin^2 psi S + alpha / h^2),
     while a correct XPBD projection (first sweep, multiplier 0) has alpha / h^2 in place of alpha / (h^2 sin^2 psi).
     The compliance is divided by sin^2 psi: about the flat state any alpha > 0 gives no linear stiffness at all, and
     for psi^2 S << alpha / h^2 the projection is -r w psi^3 grad psi h^2 / alpha, the force of a quartic hinge energy
     r psi^4 / (4 alpha), whatever h.  bending_compliance is not an inverse stiffness.
  2. At alpha = 0 the projection is linear, dp = -r w psi grad psi / S, which with equal masses does not depend on m:
     a step is z' = (I - r G)^n_b (2 z - z_prev), G = sum_e (Pi b_e)(Pi b_e)^T / |Pi b_e|^2 (b_e = grad psi_e, Pi the
     free particles).  A mode of G with eigenvalue mu has lambda^2 - 2 p lambda + p = 0, p = (1 - r mu)^n_b, as in
     exp4_tofu/theory/pbd_linear.py.  The hinge is a spring k_e = r m / (h^2 |b_e|^2).  A plate of rigidity D is the hinge
     energy sum_e (k_e / 2) psi_e^2 with k_e = D |e|^2 / A_e (A_e the two triangles' area): on an equilateral mesh of
     side l, k_e = 2 D / sqrt(3), isotropic (checked numerically, a cylinder at 0 to 90 degrees, to 0.3 %).  There
     |b_e|^2 = 16 / (3 l^2) and m = rho_A sqrt(3) l^2 / 2, so D_eff = 9 r rho_A l^4 / (64 h^2).  The rigidity is
     set by h, dx and the relaxation, not by the compliance; r is bounded by the step's stability, r mu_max <= 4/3.
  3. psi is read through acos(n1 . n2) near -1, where 1 + n1 . n2 = psi^2 / 2 has lost its digits below psi ~
     sqrt(2 eps): about 2e-8 rad in float64 and 5e-4 rad in float32 (Genesis's default precision).  Below that the
     constraint sees noise or a flat hinge.

The hanging sheet (bending off): about PBD's equilibrium x = P(x + g h^2), the out-of-plane step is
z' = Q (2 z - z_prev), Q = prod_k (I - T_k) over the stretch sweeps, T_k the graph Laplacian of the edges with
weights r C_e / ((2 + m alpha / h^2) |n_e|) (one free end: 1 + m alpha / h^2) at the in-plane state of sweep k.
The stretch constraint is the only restoring force, through the edges' strain at equilibrium.  This leaves out the
particle collisions, which act at equilibrium once the stretched sheet's lateral contraction brings particles closer
than particle_size (HangTheory.fixed_point_error is then nonzero), and the motion's own stretch, which exceeds the
static one per step once h is small (PBD's linear range shrinks with h).  Edges compressed by the contraction give Q
eigenvalues above 1 (wrinkling, with no bending to stop it) on the finer meshes.

  python theory/genesis_pbd_theory.py        # checks against Genesis at a few points
"""

import sys
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix, diags, identity
from scipy.sparse.linalg import eigsh

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))          # exp5_cloth, for its packages

from theory import common as C  # noqa: E402
from engines import hang  # noqa: E402
from engines import strip  # noqa: E402


def hinge_gradients(X, inner):
    """grad psi of every hinge, flat sheet in the x-y plane: b (n_hinges, 4) on the z of (v0, v1, v2, v3).
    psi = z2'/h2 + z3'/h3, z' the height above the edge line; b is the null vector of (1, x, y)."""
    P = X[inner][:, :, :2]
    b = np.zeros((len(inner), 4))
    for i, p in enumerate(P):
        A = np.vstack([np.ones(4), p[:, 0], p[:, 1]])
        _, _, Vt = np.linalg.svd(A)
        v = Vt[-1]
        e = p[1] - p[0]
        h2 = abs(e[0] * (p[2] - p[0])[1] - e[1] * (p[2] - p[0])[0]) / np.linalg.norm(e)
        b[i] = v / v[2] / h2
    return b


class StripTheory:
    """The strip's out-of-plane step, reduced to z and small angles (sin psi = psi), with Genesis's exact scaling of
    the compliance.  At alpha = 0 it is the linear step."""

    def __init__(self, cl):
        self.X, self.free, self.m = cl.X, cl.free, cl.mass
        inner = cl.inner
        keep = self.free[inner].any(1)                   # Genesis skips a hinge whose four particles are fixed
        self.inner = inner[keep]
        b = hinge_gradients(self.X, self.inner)
        self.b = b
        n = len(self.X)
        rows = np.repeat(np.arange(len(self.inner)), 4)
        self.B = csr_matrix((b.ravel(), (rows, self.inner.ravel())), shape=(len(self.inner), n))
        bf = b * self.free[self.inner]
        self.Bf = csr_matrix((bf.ravel(), (rows, self.inner.ravel())), shape=(len(self.inner), n))
        self.s = np.asarray(self.Bf.multiply(self.Bf).sum(1)).ravel()          # |Pi b_e|^2
        self.BfT = self.Bf.T.tocsr()
        idx = np.where(self.free)[0]
        Gf = (self.BfT @ diags(1 / self.s) @ self.Bf)[idx][:, idx]
        self.G, self.idx = Gf, idx
        self._eig = None

    def eig(self, k=8):
        if self._eig is None:
            w, V = eigsh(self.G.tocsc(), k=k, sigma=-1e-9, which="LM")
            o = np.argsort(w)
            self._eig = (w[o], V[:, o])
        return self._eig

    def r_max(self):
        mu_max = eigsh(self.G.tocsc(), k=1, which="LA", return_eigenvectors=False)[0]
        return float(4 / 3 / mu_max)

    def mode_overlap(self, mode=0):
        """The eigenvector of G closest to the cantilever's mode: (index, mu, overlap^2 with the mass weights)."""
        w, V = self.eig()
        shape = strip.phi(self.X[self.idx, 0], mode)
        shape /= np.linalg.norm(shape)
        ov = (V.T @ shape) ** 2
        j = int(np.argmax(ov))
        return j, float(w[j]), float(ov[j])

    def linear_mode(self, h, r, n_b=1, mode=0):
        """omega / omega_0 and zeta of the G mode nearest the cantilever's, at zero compliance."""
        j, mu, ov = self.mode_overlap(mode)
        p = (1 - r * mu) ** n_b
        w0 = strip.omega_continuum(mode)
        if not 0 < p < 1:
            return dict(omega_ratio=np.nan, zeta=np.nan, mu=mu, overlap=ov)
        wd = np.arccos(np.sqrt(p)) / h
        s = -np.log(p) / (2 * h)
        wn = np.hypot(wd, s)
        return dict(omega_ratio=float(wn / w0), zeta=float(s / wn), mu=mu, overlap=ov)

    def simulate(self, h, alpha=0.0, r=0.1, c=0.0, mode=0, amp=1e-5, n_b=1, n_periods=strip.N_PERIODS,
                 samples=strip.N_SAMPLES, return_series=False):
        """The reduced step, started and read as genesis_pbd_cloth.Strip.run reads Genesis."""
        from engines.genesis_pbd_cloth import measure, samples_for
        w0 = strip.omega_continuum(mode)
        samples = samples_for(self.linear_mode(h, r, n_b, mode)["omega_ratio"], n_periods, samples)
        x = self.X[:, 0]
        shape = np.where(self.free, strip.phi(x, mode), 0.0) / strip.phi(np.array([strip.L]), mode)[0]
        msk = np.where(self.free, self.m, 0.0)
        wts = msk * shape / np.sum(msk * shape * shape)
        v = amp * w0 * shape
        z = np.zeros(len(self.X))
        n_steps = int(round(n_periods * 2 * np.pi / w0 / h))
        every = max(1, n_steps // samples)
        ma = self.m * alpha / h**2
        ts, qs = [], []
        for k in range(1, n_steps + 1):
            if c:
                v = v - c * np.abs(v) * v * h / self.m
            z0 = z
            z = z + h * v
            for _ in range(n_b):
                psi = self.B @ z
                if alpha == 0.0:
                    f = r * psi / self.s
                else:
                    f = r * psi**3 / (psi**2 * self.s + ma)
                z = z - self.BfT @ f
            v = (z - z0) / h
            if k % every == 0:
                ts.append(k * h)
                qs.append(wts @ z)
                if not np.isfinite(qs[-1]) or abs(qs[-1]) > 1e3:
                    break
        ts, qs = np.array(ts), np.array(qs)
        w, zt = measure(ts, qs, w0)
        out = dict(omega_ratio=w / w0, zeta=zt)
        if return_series:
            out["t"], out["q"] = ts, qs
        return out

    def fit_alpha(self, h, amp=1e-5, r=0.1, mode=0):
        """The compliance at which the reduced step gives omega_0 (no drag); nan if zero compliance is too soft."""
        from scipy.optimize import brentq
        top = self.simulate(h, 0.0, r, amp=amp, mode=mode)["omega_ratio"]
        if not top > 1:
            return dict(alpha=np.nan, omega_zero=top)
        f = lambda la: np.log(self.simulate(h, float(np.exp(la)), r, amp=amp, mode=mode)["omega_ratio"])  # noqa
        # the crossover alpha ~ h^2 psi^2 |b|^2 / m, psi ~ amp curvature dx
        a0 = h**2 * (amp * (strip.BETA_L[0] / strip.L) ** 2) ** 2 * 16 / 3 / self.m
        lo, hi = np.log(a0) - 2, np.log(a0) + 2
        while f(lo) < 0:
            lo -= 2
        while f(hi) > 0:
            hi += 2
        la = brentq(f, lo, hi, xtol=1e-6)
        res = self.simulate(h, float(np.exp(la)), r, amp=amp, mode=mode)
        return dict(alpha=float(np.exp(la)), zeta=res["zeta"], omega_zero=top)

    def fit_relax(self, h, amp=1e-5, n_b=1):
        """The relaxation at zero compliance at which the linear step gives omega_0."""
        from scipy.optimize import brentq
        f = lambda lr: np.log(self.simulate(h, 0.0, float(np.exp(lr)), amp=amp, n_b=n_b)["omega_ratio"])  # noqa
        lin = self.linear_mode(h, 0.1)
        g = 0.1 / lin["omega_ratio"] ** 2 if np.isfinite(lin["omega_ratio"]) else 0.1
        rmax = self.r_max()
        if g > rmax or not f(np.log(rmax) - 1e-6) >= 0:
            return dict(relax=np.nan, r_max=rmax, guess=g)
        lo, hi = np.log(g) - 0.05, min(np.log(g) + 0.05, np.log(rmax) - 1e-6)
        while f(lo) > 0:
            lo -= 0.3
        while f(hi) < 0:
            hi = min(hi + 0.3, np.log(rmax) - 1e-6)     # f >= 0 there, checked above
        lr = brentq(f, lo, hi, xtol=1e-9)
        res = self.simulate(h, 0.0, float(np.exp(lr)), amp=amp, n_b=n_b)
        return dict(relax=float(np.exp(lr)), zeta=res["zeta"], r_max=rmax)


def d_eff_equilateral(h, dx, r=0.1, n_b=1):
    """D_eff of the zero-compliance hinge on an equilateral mesh of side dx (small r mu)."""
    return 9 * n_b * r * C.RHO_A * dx**4 / (64 * h**2)


def alpha_nominal(D=C.D0):
    """The compliance of an XPBD hinge (multiplier kept) for a plate of rigidity D on an equilateral mesh:
    1 / k_e = sqrt(3) / (2 D)."""
    return np.sqrt(3) / (2 * D)


# ------------------------------------------------------------------ hanging sheet
def stretch_sweep(x, edges, l0, free, m, r, alpha, h):
    """One of Genesis's stretch sweeps (pbd_solver.py:600-617), in numpy."""
    w = free / m
    n = x[edges[:, 0]] - x[edges[:, 1]]
    ln = np.linalg.norm(n, axis=1)
    Cc = ln - l0
    w1, w2 = w[edges[:, 0]], w[edges[:, 1]]
    den = w1 + w2 + alpha / h**2
    # an edge between two fixed particles is 0 / 0 in Genesis too, but only the fixed particles take it
    dp = (-r * Cc / np.where(den > 0, den, 1.0) / ln)[:, None] * n
    d = np.zeros_like(x)
    np.add.at(d, edges[:, 0], dp * w1[:, None])
    np.add.at(d, edges[:, 1], -dp * w2[:, None])
    return x + d * free[:, None]


def settle_numpy(X, edges, l0, free, m, h, n_s=4, r=0.3, alpha=0.0, beta=0.05, tol=1e-9, max_steps=10**6):
    """PBD's equilibrium under gravity -y, by the same heavy-ball relaxation as genesis_pbd_cloth.Hang.settle, with
    the numpy sweep: returns (x_eq, steps)."""
    f = free.astype(float)
    g = np.array([0.0, -C.G, 0.0])
    x = X.copy()
    v = np.zeros_like(x)
    for k in range(1, max_steps + 1):
        v = v + g * h * f[:, None]
        xp = x + v * h * f[:, None]
        for _ in range(n_s):
            xp = stretch_sweep(xp, edges, l0, f, m, r, alpha, h)
        v = (xp - x) / h * (1 - beta)
        x = xp
        if k % 20 == 0:
            vm = np.abs(v).max() / (1 - beta)
            if vm < tol or not np.isfinite(vm):
                break
    return x, k


class HangTheory:
    """The out-of-plane step about PBD's equilibrium: Genesis's own (cl.x_eq after cl.settle()), or x_eq given
    (settle_numpy) for another step, iteration count or relaxation."""

    def __init__(self, cl, n_s=4, r=0.3, alpha=0.0, x_eq=None, h=None):
        self.cl, self.h = cl, (cl.h if h is None else h)
        x = (cl.x_eq if x_eq is None else x_eq).copy()
        self.x_eq = x
        free = cl.free.astype(float)
        m = cl.mass
        e, l0 = cl.edges, cl.edge_len
        g = np.array([0.0, -C.G, 0.0])
        xs = [x + free[:, None] * g * self.h**2]
        for _ in range(n_s):
            xs.append(stretch_sweep(xs[-1], e, l0, free, m, r, alpha, self.h))
        self.x_swept = xs[-1]           # the state the collision kernel sees (pbd_solver.py:432-435)
        self.fixed_point_error = float(np.abs(xs[-1] - x).max())
        n = len(x)
        idx = np.where(cl.free)[0]
        Q = identity(len(idx), format="csr")
        w = free / m
        for xk in xs[:-1]:
            nv = xk[e[:, 0]] - xk[e[:, 1]]
            ln = np.linalg.norm(nv, axis=1)
            w1, w2 = w[e[:, 0]], w[e[:, 1]]
            den = w1 + w2 + alpha / self.h**2
            coef = r * (ln - l0) / (np.where(den > 0, den, 1.0) * ln)
            # dz1 = -coef w1 (z1 - z2), dz2 = +coef w2 (z1 - z2)
            rows = np.concatenate([e[:, 0], e[:, 0], e[:, 1], e[:, 1]])
            cols = np.concatenate([e[:, 0], e[:, 1], e[:, 0], e[:, 1]])
            vals = np.concatenate([coef * w1, -coef * w1, -coef * w2, coef * w2])
            T = coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr()[idx][:, idx]
            Q = (identity(len(idx), format="csr") - T) @ Q
        self.Q, self.idx = Q.tocsr(), idx
        self.strain_top = None

    def modes(self, k=6):
        """The k slowest out-of-plane modes: (omega, zeta, overlap with the chain's modes 1-3)."""
        Qd = self.Q.toarray()
        p, V = np.linalg.eig(Qd)
        o = np.argsort(-p.real)
        p, V = p[o].real, V[:, o].real
        out = []
        for j in range(k):
            pj = p[j]
            if not 0 < pj < 1:
                out.append(dict(p=float(pj)))
                continue
            wd = np.arccos(np.sqrt(pj)) / self.h
            s = -np.log(pj) / (2 * self.h)
            out.append(dict(omega=float(np.hypot(wd, s)), zeta=float(s / np.hypot(wd, s)), p=float(pj)))
        return out, V

    def shape(self, mode=0):
        cl = self.cl
        y = self.x_eq[:, 1]
        s = y - y[cl.free].min()
        return np.where(cl.free, hang.shape(s * hang.L / s[cl.free].max(), mode), 0.0)[self.idx]

    def chain_modes(self, n_modes=3):
        """For each of the chain's modes, the eigenmode of Q nearest its shape: omega / omega_0, zeta, overlap."""
        p, V = np.linalg.eig(self.Q.toarray())
        V = V / np.linalg.norm(V, axis=0)
        out = []
        for n in range(n_modes):
            sh = self.shape(n)
            sh = sh / np.linalg.norm(sh)
            ov = np.abs(V.T @ sh) ** 2
            j = int(np.argmax(ov))
            pj = p[j]
            row = dict(overlap=float(ov[j]), p=complex(pj).real, p_imag=complex(pj).imag)
            pj = complex(pj).real
            if 0 < pj < 1:
                wd = np.arccos(np.sqrt(pj)) / self.h
                s = -np.log(pj) / (2 * self.h)
                wn = np.hypot(wd, s)
                row.update(omega_ratio=float(wn / hang.omega_continuum(n)), zeta=float(s / wn))
            out.append(row)
        return out

    def simulate(self, mode=0, amp=hang.U_AMP, n_periods=hang.N_PERIODS, samples=hang.N_SAMPLES,
                 return_series=False):
        """The linear out-of-plane step, started and read as genesis_pbd_cloth.Hang.run reads Genesis."""
        cl = self.cl
        w0 = hang.omega_continuum(mode)
        shape = self.shape(mode)
        m = np.full(len(self.idx), cl.mass)
        wts = m * shape / np.sum(m * shape * shape)
        h = self.h
        v = amp * w0 * shape
        z = np.zeros(len(self.idx))
        n_steps = int(round(n_periods * 2 * np.pi / w0 / h))
        every = max(1, n_steps // samples)
        ts, qs = [], []
        for k in range(1, n_steps + 1):
            z0 = z
            z = self.Q @ (z + h * v)
            v = (z - z0) / h
            if k % every == 0:
                ts.append(k * h)
                qs.append(wts @ z)
        ts, qs = np.array(ts), np.array(qs)
        w, zt = C.measure(ts, qs, w0, 0.01)
        out = dict(omega_ratio=w / w0, zeta=zt)
        if return_series:
            out["t"], out["q"] = ts, qs
        return out


if __name__ == "__main__":
    from engines import genesis_pbd_cloth as G
    import sys
    for dx, h in (((0.01, 1e-3), (0.005, 2e-4)) if "--hang" not in sys.argv else ()):
        cl = G.Strip(dx, h)
        th = StripTheory(cl)
        j, mu, ov = th.mode_overlap()
        print(f"strip dx {dx * 1e3:.1f} mm h {h * 1e3:.2f} ms: G mode {j}, mu {mu:.4e}, overlap {ov:.4f}, "
              f"r_max {th.r_max():.4f}, D_eff(equilateral)/D {d_eff_equilateral(h, dx) / C.D0:.4f}")
        for alpha in (0.0, 1e-6, 1e-5):
            gsr = cl.run(bending_compliance=alpha or G.ALPHA_ZERO)
            thr = th.simulate(h, alpha)
            print(f"  alpha {alpha:.0e}: Genesis {gsr['omega_ratio']:.6f} {gsr['zeta']:.6f}  "
                  f"theory {thr['omega_ratio']:.6f} {thr['zeta']:.6f}", flush=True)
        lin = th.linear_mode(h, 0.1)
        print(f"  eigen: {lin['omega_ratio']:.6f} {lin['zeta']:.6f}")
        gsr = cl.run(bending_compliance=1e-6, air_resistance=0.2)
        thr = th.simulate(h, 1e-6, c=0.2)
        print(f"  alpha 1e-6, c 0.2: Genesis {gsr['omega_ratio']:.6f} {gsr['zeta']:.6f}  "
              f"theory {thr['omega_ratio']:.6f} {thr['zeta']:.6f}", flush=True)
    cl = G.Hang(0.04, 2e-3)
    print(cl.settle(), cl.stretch())
    th = HangTheory(cl)
    print("fixed point error", th.fixed_point_error)
    md, _ = th.modes()
    for mode in range(3):
        gsr = cl.run(mode)
        thr = th.simulate(mode)
        print(f"hang mode {mode + 1}: Genesis {gsr['omega_ratio']:.6f} {gsr['zeta']:.6f}  "
              f"theory {thr['omega_ratio']:.6f} {thr['zeta']:.6f}  eigen {md[mode]}", flush=True)

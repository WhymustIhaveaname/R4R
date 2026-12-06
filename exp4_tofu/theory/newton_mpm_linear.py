"""The theory of Newton's implicit MPM on the free block: its step, linearized, and its lowest mode.

Newton 1.8.0's SolverImplicitMPM (engines/newton_mpm.py), with no yield, at the experiment's
amplitude (strain 1e-3): the particles stay where they started to first order, so the weights are
constants and a step is linear.  Each step

  1. scatters the particles' momentum m (v_p + C_p (x_i - x_p)) to the trilinear (Q1) grid with
     the weights N_i(x_p), and divides by the node's mass M_i = sum_p m N_i(x_p) + air_drag h dx^3;
  2. solves for the grid velocity v and a stress on the strain basis S (one constant per cell,
     "P0"; a linear field per cell, "P1d"; a trilinear one, "Q1d", the arm's), the strain on S being
     the L2 projection, in the particles' quadrature (each particle its volume p^3), of the
     particles' sym(grad v):
        M (v - v*) = -h B^T sigma,   sigma = E D [e + (h + d) Pi sym(grad v)],   e' = e + h Pi sym(grad v),
     D Hooke's law at E = 1, d the Kelvin-Voigt time (mpm:damping);
  3. gathers v_p = sum N_i v_i and C_p = sum v_i grad N_i^T back, and moves the particles by h v_p.

e is the projection of the grid's summed displacement U, so with K = E B^T D Pi grad (the mixed
stiffness: Hooke's law on the projected strain, the particles' quadrature) the state is (U, V) on
the grid:

  (M + h (h + d) K) v = A V - h K U,   U' = U + h v,   V' = v,

A the transfer there and back (A V the momentum the particles carry to the grid).  That is
backward Euler with damping d K, on the mixed stiffness and the lumped mass, but for A: the
particles keep only an affine velocity of the grid's trilinear one, which is where the step loses
energy beyond backward Euler's.

measured() runs this map from the runs' start and fits E* and d* through common.fit, as
run_flow fits Newton; eigen() gives the step's eigenvalue nearest a mode (newton_jello uses it).
With a converged solve Newton's runs follow it to the float32 resolution of their strain.

  python theory/newton_mpm_linear.py --jobs N      # every (dx, h) of run_flow, as parts
  python theory/newton_mpm_linear.py --merge       # results/newton_mpm_theory.json
"""

import os
import sys
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
from scipy.sparse import coo_matrix, diags, kron, identity  # noqa: E402
from scipy.sparse.linalg import splu  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))          # exp4_tofu, for its packages

from theory import common as c  # noqa: E402

AIR_DRAG = 1.0     # Newton's default (SolverImplicitMPM.Config.air_drag)


def strain_basis(xi, basis):
    """The strain basis's functions at the particles' local coordinates xi in [0, 1)^3: (n, k)."""
    one = np.ones((len(xi), 1))
    if basis == "P0":
        return one
    if basis == "P1d":
        return np.concatenate([one, xi - 0.5], 1)
    if basis == "Q1d":
        x, y, z = (xi - 0.5).T
        return np.stack([np.ones(len(xi)), x, y, z, x * y, y * z, x * z, x * y * z], 1)
    raise ValueError(basis)


def hooke_voigt(nu):
    """D at E = 1 on [exx, eyy, ezz, eyz, exz, exy] (tensor components): psi = e^T D e / 2."""
    lam = nu / ((1 + nu) * (1 - 2 * nu))
    mu = 1 / (2 * (1 + nu))
    D = 2 * mu * np.diag([1.0, 1, 1, 2, 2, 2])
    D[:3, :3] += lam
    return D


class LinearNewtonMPM:
    """The step's matrices for particles X of volume p^3 on a grid of dx (nodes at (k + 1/2) dx).

    held(nodes) -> bool: the grid nodes held (a kinematic particle's), dropped from the state."""

    def __init__(self, X, p, dx, nu=c.NU, rho=c.RHO, basis="Q1d", held=None):
        X = np.asarray(X, float)
        self.X, self.p, self.dx, self.rho, self.basis = X, p, dx, rho, basis
        vol = p**3
        m = rho * vol
        self.m, self.vol = m, vol
        cell = np.floor(X / dx + 0.5).astype(int)
        xi = X / dx + 0.5 - cell
        corners = np.stack(np.meshgrid(*[np.arange(2)] * 3, indexing="ij"), -1).reshape(-1, 3)   # 8
        node = cell[:, None, :] - 1 + corners[None]                                              # (n, 8, 3)
        f = np.where(corners[None] == 1, xi[:, None, :], 1 - xi[:, None, :])                     # (n, 8, 3)
        N = f.prod(2)
        sign = np.where(corners == 1, 1.0, -1.0)                                                  # d f / d xi
        grad = np.stack([sign[None, :, k] * np.prod(np.delete(f, k, 2), 2) for k in range(3)], 2) / dx
        keys, inv = np.unique(node.reshape(-1, 3), axis=0, return_inverse=True)
        inv = inv.reshape(len(X), 8)
        keep = np.ones(len(keys), bool) if held is None else ~held((keys + 0.5) * dx)
        new = np.cumsum(keep) - 1
        self.nodes = (keys[keep] + 0.5) * dx
        ng = int(keep.sum())
        self.ng = ng
        ok = keep[inv]
        rows = new[inv]
        cols = np.broadcast_to(np.arange(len(X))[:, None], inv.shape)
        self.W = coo_matrix((N[ok], (rows[ok], cols[ok])), shape=(ng, len(X))).tocsr()
        self.mass = m * np.asarray(self.W.sum(1)).ravel()
        # A_ij = sum_p m N_i (N_j + grad N_j . (x_i - x_p)), the APIC transfer there and back, per component
        xn = (keys[inv] + 0.5) * dx                                                               # (n, 8, 3)
        d = xn - X[:, None, :]
        taylor = N[:, None, :] + np.einsum("pjk,pik->pij", grad, d)                               # [p, i, j]
        Ai = np.broadcast_to(rows[:, :, None], taylor.shape)
        Aj = np.broadcast_to(rows[:, None, :], taylor.shape)
        okk = ok[:, :, None] & ok[:, None, :]
        vals = m * N[:, :, None] * taylor
        self.A = coo_matrix((vals[okk], (Ai[okk], Aj[okk])), shape=(ng, ng)).tocsr()
        # the stiffness: per cell, the projection of each particle's sym grad on the strain basis
        S = np.zeros((len(X), 6, 8, 3))                       # sym grad: e[voigt] from u[node, comp]
        for a, b, r in ((0, 0, 0), (1, 1, 1), (2, 2, 2), (1, 2, 3), (0, 2, 4), (0, 1, 5)):
            S[:, r, :, a] += 0.5 * grad[:, :, b]
            S[:, r, :, b] += 0.5 * grad[:, :, a]
        D = hooke_voigt(nu)
        cid = np.unique(cell, axis=0, return_inverse=True)[1].ravel()
        order = np.argsort(cid, kind="stable")
        starts = np.flatnonzero(np.r_[True, np.diff(cid[order]) != 0])
        counts = np.diff(np.r_[starts, len(order)])
        Ki, Kj, Kv = [], [], []
        for n_c in np.unique(counts):                          # the cells of n_c particles, at once
            first = starts[counts == n_c]
            ps = order[first[:, None] + np.arange(n_c)]        # (cells, n_c)
            Phi = strain_basis(xi[ps.ravel()], basis).reshape(len(first), n_c, -1)
            G = np.einsum("cpk,cpl->ckl", Phi, Phi)            # equal volumes: they cancel
            # the projection on the particles, of rank below the basis's in a cell that the particles
            # fill in one layer (Newton drops those modes)
            Pi = np.einsum("cpk,ckl,cql->cpq", Phi, np.linalg.pinv(G, rcond=1e-6, hermitian=True), Phi)
            Sc = S[ps].reshape(len(first), n_c, 6, 24)
            # K_c = vol sum_pq Pi_pq S_p^T D S_q, its rows and columns the cell's 8 nodes
            Kc = vol * np.einsum("cpq,cpri,rs,cqsj->cij", Pi, Sc, D, Sc, optimize=True)
            idx = rows[ps[:, 0]]                               # (cells, 8)
            okn = ok[ps[:, 0]]
            dof = (3 * idx[:, :, None] + np.arange(3)).reshape(len(first), 24)
            okd = np.repeat(okn, 3, axis=1)
            sel = okd[:, :, None] & okd[:, None, :]
            Ki.append(np.broadcast_to(dof[:, :, None], Kc.shape)[sel])
            Kj.append(np.broadcast_to(dof[:, None, :], Kc.shape)[sel])
            Kv.append(Kc[sel])
        self.K1 = coo_matrix((np.concatenate(Kv), (np.concatenate(Ki), np.concatenate(Kj))),
                             shape=(3 * ng, 3 * ng)).tocsr()               # at E = 1, interleaved dofs
        self.A3 = kron(self.A, identity(3), format="csr")
        self.W3 = kron(self.W, identity(3), format="csr")

    def masses(self, h, air_drag=AIR_DRAG):
        return np.repeat(self.mass + air_drag * h * self.dx**3, 3)

    def simulate(self, E, d, h, v0, weights, steps, air_drag=AIR_DRAG, shape=None, transfer=True):
        """The mode's amplitude q at the given step indices, as the runs measure it: the particles start
        at v0 (n, 3) with C = 0, and U, V start from the scatter of m v0.  With `shape` (n, 3), also the
        rest of the motion's peak at those steps (common.unstable reads it, as the runs do); returns
        (q, rest).  transfer=False carries the grid's momentum M_p V to the next step whole (M_p the
        particles' masses on the nodes, without the air drag that M holds), in place of the
        particles' A V: the same step with a lossless transfer.  On a GPU (torch) if one is
        visible: each step's system by conjugate gradients to 1e-13, warm-started from the last
        step's v; else by SuperLU."""
        M = self.masses(h, air_drag)
        K = E * self.K1
        Q = (diags(M) + h * (h + d) * K).tocsr()
        P = self.m * (self.W3 @ v0.ravel())
        A = self.A3 if transfer else diags(np.repeat(self.mass, 3)).tocsr()
        try:
            import torch
            gpu = torch.cuda.is_available()
        except ImportError:
            gpu = False
        if gpu:
            q, rest = self._simulate_torch(Q, K, A, h, P, weights, steps, shape)
            return q if shape is None else (q, rest)
        # symmetric: an ordering of A + A^T fills in less than SuperLU's default, 2.4 times faster solves
        lu = splu(Q.tocsc(), permc_spec="MMD_AT_PLUS_A", options={"SymmetricMode": True})
        U = np.zeros(3 * self.ng)
        V = None
        q = np.full(len(steps), np.nan)
        rest = np.full(len(steps), np.nan)
        j = 0
        for n in range(1, steps[-1] + 1):
            rhs = (P if V is None else A @ V) - h * (K @ U)
            V = lu.solve(rhs)
            U = U + h * V
            if n == steps[j]:
                u = (self.W3.T @ U).reshape(-1, 3)
                q[j] = np.sum(weights * u)
                if shape is not None:
                    rest[j] = np.abs(u - q[j] * shape).max()
                j += 1
        return q if shape is None else (q, rest)

    def _simulate_torch(self, Q, K, A, h, P, weights, steps, shape=None, rtol=1e-13):
        import torch
        dev = torch.device("cuda")

        def sp(A):
            A = A.tocsr()
            return torch.sparse_csr_tensor(torch.as_tensor(A.indptr), torch.as_tensor(A.indices),
                                           torch.as_tensor(A.data), size=A.shape, dtype=torch.float64, device=dev)
        Qt, Kt, At, Wt = sp(Q), sp(K), sp(A), sp(self.W3.T)
        Rt = torch.as_tensor(self.W3 @ weights.ravel(), device=dev)        # q = R . U
        St = None if shape is None else torch.as_tensor(shape.ravel(), device=dev)
        dinv = torch.as_tensor(1 / Q.diagonal(), device=dev)
        U = torch.zeros(Q.shape[0], dtype=torch.float64, device=dev)
        V = torch.zeros_like(U)
        Pt = torch.as_tensor(P, device=dev)
        q = np.full(len(steps), np.nan)
        rest = np.full(len(steps), np.nan)
        j = 0
        for n in range(1, steps[-1] + 1):
            b = (Pt if n == 1 else At @ V) - h * (Kt @ U)
            x = V.clone()                                  # warm start: the last step's v
            r = b - Qt @ x
            z = dinv * r
            p = z.clone()
            rz = torch.dot(r, z)
            bn = torch.linalg.norm(b)
            for _ in range(5000):
                Ap = Qt @ p
                a = rz / torch.dot(p, Ap)
                x += a * p
                r -= a * Ap
                if torch.linalg.norm(r) < rtol * bn:
                    break
                z = dinv * r
                rz_new = torch.dot(r, z)
                p = z + (rz_new / rz) * p
                rz = rz_new
            V = x
            U = U + h * V
            if n == steps[j]:
                qj = torch.dot(Rt, U)
                q[j] = float(qj)
                if St is not None:
                    rest[j] = float((Wt @ U - qj * St).abs().max())
                j += 1
        return q, rest

    def eigen(self, E, d, h, sigma, U0, air_drag=AIR_DRAG, tol=1e-13, project=None):
        """The step's eigenvalue at (E, d) nearest sigma, by Rayleigh quotient iteration from U0 (3 ng).

        From U' = lambda U, V = (lambda - 1) U / h: lambda^2 Q U - lambda (A + Q - h^2 K) U + A U = 0,
        Q = M + h (h + d) K; as the companion pencil z = (U, lambda U).  project(U) -> U, if given, keeps
        each iterate in one symmetry class (a mirror's parity), so that the iteration cannot pass to a
        mode of another class however close its eigenvalue."""
        from scipy.sparse import bmat
        n = 3 * self.ng
        M = diags(self.masses(h, air_drag))
        K = E * self.K1
        Q = (M + h * (h + d) * K).tocsr()
        Id = identity(n, format="csr")
        Ap = bmat([[None, Id], [-self.A3, self.A3 + Q - h * h * K]]).tocsc()
        Bp = bmat([[Id, None], [None, Q]]).tocsc()
        z = np.concatenate([U0, sigma * U0]).astype(complex)
        for _ in range(60):
            z = splu((Ap - sigma * Bp).tocsc()).solve(Bp @ z)
            if project is not None:
                z = np.concatenate([project(z[:n]), project(z[n:])])
            z /= np.linalg.norm(z)
            new = np.vdot(z, Ap @ z) / np.vdot(z, Bp @ z)
            done = abs(new - sigma) < tol
            sigma = new
            if done:
                break
        else:
            raise RuntimeError("the Rayleigh quotient iteration did not converge")
        lam = sigma
        s, wd = -np.log(abs(lam)) / h, np.angle(lam) / h
        wn = np.hypot(s, wd)
        return wn, s / wn, lam, z[:n]


def block(dx):
    """The free block's particles where engines/newton_mpm puts them, and their offsets from its centre."""
    from engines import newton_mpm as nm
    lower = nm.aligned_lower(c.SIDES, dx)
    X = nm.lattice(lower, c.SIDES, dx / 2)
    return X, X - (lower + c.HALF)


def measured(dx, h, basis=None, air_drag=AIR_DRAG, starts=None):
    """(E*/E, zeta*, misfit, zeta at E* with d = 0, the same with a lossless transfer) of the linearized
    step through common.fit, as run_flow fits Newton: a rollout whose motion outside the mode grows
    (common.unstable) reads as no mode, as in the runs.  The two zetas at d = 0 differ by the transfer's
    damping alone: the same step, masses (with the air drag), start and reading, the grid's momentum
    carried whole in the second."""
    from engines import newton_mpm as nm
    basis = basis or nm.STRAIN_BASIS
    X, Xc = block(dx)
    L = LinearNewtonMPM(X, dx / 2, dx, basis=basis)
    shape = c.mode_shape(Xc)
    v0 = c.amplitude() * shape + c.seeded_noise(Xc, np.ones(len(Xc)))
    weights = c.modal_weights(shape, np.ones(len(Xc)))
    steps = c.sample_steps(h)
    t = steps * h

    def at(r, z, transfer=True):
        q, rest = L.simulate(c.E0 * r, c.damping_param("stiffness", z), h, v0, weights, steps, air_drag,
                             shape=shape, transfer=transfer)
        if c.unstable(rest):
            q[:] = np.nan
        return c.measure(t, q)
    if starts is None:
        e, z = c.time_prediction("backward_euler_beta", h)
        starts = [(np.log(modal_S(dx, basis) * e), z)]
    E, Z, misfit, _ = c.fit(at, starts)
    return E, Z, misfit, at(E, 0.0)[1], at(E, 0.0, transfer=False)[1]


def modal_S(dx, basis="Q1d"):
    """S = (omega0 / omega)^2, omega the elastic mode of the mixed stiffness K on the lumped masses M (the
    step as h -> 0 without the transfer) that is the continuum's lowest: the eigenpairs near omega0
    (P0 and P1d have spurious modes, P0 dozens of zero energy), the one of the largest overlap, in M,
    with the continuum's mode at the nodes.  The file also keeps the lowest modes above zero energy."""
    import json
    path = c.CACHE / f"newton_mpm_S_{basis}_{dx:.6f}.json"
    if path.exists():
        return json.loads(path.read_text())["S"]
    from scipy.sparse.linalg import eigsh
    X, Xc = block(dx)
    L = LinearNewtonMPM(X, dx / 2, dx, basis=basis)
    m = L.masses(0.0, 0.0)
    w0 = c.omega0()
    phi = c.mode_shape(L.nodes - (X - Xc)[0]).ravel()
    for k in (8, 32, 128):              # P0's spurious modes crowd the target: widen until it is found
        w2, V = eigsh(c.E0 * L.K1, k=min(k, 3 * L.ng - 2), M=diags(m), sigma=(0.95 * w0) ** 2, which="LM")
        overlap = np.abs(V.T @ (m * phi)) / np.sqrt(np.sum(m * phi * phi) * np.sum(m[:, None] * V * V, 0))
        j = int(np.argmax(overlap))
        if overlap[j] > 0.9:
            break
    else:
        raise RuntimeError(f"no mode of {basis} at dx = {dx} near the continuum's: the largest overlap among "
                           f"{len(w2)} eigenpairs is {overlap[j]:.3f}")
    w = float(np.sqrt(w2[j]))
    k = min(120, 3 * L.ng - 2)
    low = np.sort(eigsh(c.E0 * L.K1, k=k, M=diags(m), sigma=-10.0, which="LM", return_eigenvectors=False))
    zero = int(np.sum(low < 1.0))
    S = (w0 / w) ** 2
    c.CACHE.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"S": S, "omega": w, "overlap": float(overlap[j]), "eigenpairs_searched": len(w2),
                                ("zero_energy_modes" if zero < k else "zero_energy_modes_at_least"): zero,
                                "lowest_above_zero": np.sqrt(low[low >= 1.0][:6]).tolist()}))
    return S


PARTS = c.RESULTS / "newton_mpm_theory_parts"


def tasks():
    """Every (dx, h) of run_flow's Newton sweep, the finest cells and smallest steps first."""
    from runs import run_flow as rf
    out = [(dx, h) for dx in rf.DXS for h in rf.H_IMPLICIT]
    return sorted(out, key=lambda t: -(1 / t[0]) ** 3 / t[1])


def run_point(dx, h):
    import json
    import time
    out = PARTS / f"{dx * 1e3:.3f}mm_{h * 1e6:.1f}us.json"
    if out.exists():
        return out.name
    t0 = time.time()
    from engines import newton_mpm as nm
    E, z, misfit, z_num, z_lossless = measured(dx, h)
    e, zt = c.time_prediction("backward_euler_beta", h)
    PARTS.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"dx": dx, "h": h, "E_ratio": E, "zeta": z, "misfit": misfit,
                               "zeta_numerical": z_num, "zeta_lossless_transfer": z_lossless, "S_modal": modal_S(dx, nm.STRAIN_BASIS), "basis": nm.STRAIN_BASIS, "time_theory": [e, zt],
                               "seconds": time.time() - t0}, indent=1))
    return out.name


def merge():
    import json
    rows = [json.loads(q.read_text()) for q in sorted(PARTS.glob("*.json"))]
    (c.RESULTS / "newton_mpm_theory.json").write_text(json.dumps(rows, indent=1))
    print("merged", len(rows))


if __name__ == "__main__":
    import argparse
    from multiprocessing import Pool
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", action="store_true")
    ap.add_argument("--task", type=int, nargs="*")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--merge", action="store_true")
    args = ap.parse_args()
    if args.count:
        print(len(tasks()))
    elif args.merge:
        merge()
    else:
        todo = [tasks()[k] for k in args.task] if args.task else tasks()
        with Pool(args.jobs, maxtasksperchild=1) as pool:
            for name in pool.starmap(run_point, todo, chunksize=1):
                print("done", name, flush=True)

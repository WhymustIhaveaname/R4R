"""MuJoCo 4.0.0's flexes of the Jello cube for pluck.py, which steps them by MJWarp.

The cube of jello_model (4.9 x 4.7 x 4.5 cm, base fixed) in pluck.py's model, with two knobs, n
cells per side and the step h:

  mj_discrete    dof="full", n^3 cells of six P1 tetrahedra, integrator="discrete"; h = H_DISCRETE
  mj_euler       the same mesh, integrator="Euler" (symplectic, the flex's damping explicit);
                 h = EULER_FRACTIONS of its stability limit
  mj_trilinear   dof="trilinear", cellcount n n n (8-node cells), integrator="discrete"; h = H_DISCRETE

MJWarp has no dof="quadratic".  The trilinear flex gets a vertex grid on its nodes (n + 1 a side),
so its mesh refines with n and nothing else is stepped.

pluck.mujoco_run renormalizes, nothing fitted: S = (C_sway / f_sway)^2, f_sway the model's own
sway at E / rho = 1 (modal: MuJoCo's masses, and the tangent of its elastic force at rest by
central differences, one colour of nodes at a time; nodes of a colour are too far apart to share a
neighbour, so each difference gives whole columns of the sparse stiffness); T and beta* backward
Euler's (discrete) or symplectic Euler's (Euler) counterterms at the model's sway.
"""

import mujoco
import numpy as np
from scipy.linalg import eigh
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import eigsh

from calibration import jello_model as jm
from engines import jello_mujoco_variants as jv
from engines import jello_sim as js

METHODS = {"mj_discrete": ("full", "discrete", (3, 4, 5, 6, 8, 10, 12, 16, 20)),
           "mj_euler": ("full", "Euler", (3, 4, 5, 6, 8, 10, 12, 16, 20)),
           "mj_trilinear": ("trilinear", "discrete", (1, 2, 3, 4, 6, 8))}
H_DISCRETE = (0.25e-3, 0.5e-3, 1e-3)
EULER_FRACTIONS = (0.25, 0.5, 0.9)


def xml(dof, n, integrator, E, beta, h, rho=js.RHO):
    count = " ".join(str(n + 1) for _ in range(3))
    spacing = " ".join(repr(float(s / n)) for s in jm.SIDES)
    cells = "" if dof == "full" else f' cellcount="{n} {n} {n}"'
    return f"""<mujoco>
  <option timestep="{float(h)!r}" gravity="0 0 0" integrator="{integrator}"/>
  <worldbody>
    <flexcomp name="cube" type="grid" dim="3" dof="{dof}"{cells} count="{count}" spacing="{spacing}"
              mass="{float(rho * np.prod(jm.SIDES))!r}" radius="0.0005">
      <contact contype="0" conaffinity="0" selfcollide="none"/>
      <elasticity young="{float(E)!r}" poisson="{js.NU!r}" damping="{float(beta)!r}"/>
      <pin gridrange="0 0 0 {n} {n} 0"/>
    </flexcomp>
  </worldbody>
</mujoco>"""


def node_grid(m):
    """Per dof body: its grid index (3 ints) and position; the dofs are 3 slides per body."""
    bodies = m.dof_bodyid[::3]
    assert np.all(m.dof_bodyid[1::3] == bodies) and np.all(m.dof_bodyid[2::3] == bodies)
    axes = np.stack([m.jnt_axis[m.dof_jntid[np.arange(k, m.nv, 3)]] for k in range(3)], 1)
    assert np.allclose(axes, np.eye(3)[None]), "dofs are not slides along x, y, z"
    P = m.body_pos[bodies].copy()
    step = np.array([np.diff(u).min() if len(u := np.unique(np.round(P[:, a], 12))) > 1 else 1.0
                     for a in range(3)])                  # one free layer: any step
    idx = np.round((P - P.min(0)) / step).astype(int)
    return idx, P


def stiffness(m, reach=1, eps=1e-7):
    """K = -d qfrc_passive / d qpos at rest, sparse, by central differences on colours of nodes
    2 reach + 1 apart in some axis, so that no row sees two perturbed nodes."""
    idx, _ = node_grid(m)
    p = 2 * reach + 1
    shape = idx.max(0) + 1
    lookup = -np.ones(shape, int)
    lookup[tuple(idx.T)] = np.arange(len(idx))
    d = mujoco.MjData(m)
    rows, cols, vals = [], [], []
    for color in np.ndindex(p, p, p):
        members = np.flatnonzero(np.all(idx % p == color, 1))
        if not len(members):
            continue
        # for each node, the member of this colour within reach of it, if any
        near = idx + (np.array(color) - idx + reach) % p - reach
        ok = np.all((near >= 0) & (near < shape), 1)
        partner = np.full(len(idx), -1)
        partner[ok] = lookup[tuple(near[ok].T)]
        have = np.flatnonzero(partner >= 0)
        for a in range(3):
            df = np.zeros(m.nv)
            for s in (1, -1):
                d.qpos[:] = m.qpos0
                d.qpos[3 * members + a] += s * eps
                d.qvel[:] = 0
                mujoco.mj_forward(m, d)
                df += s * d.qfrc_passive
            for b in range(3):
                rows.append(3 * have + b)
                cols.append(3 * partner[have] + a)
                vals.append(-df[3 * have + b] / (2 * eps))
    K = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                   shape=(m.nv, m.nv)).tocsc()
    K.eliminate_zeros()
    return (K + K.T) / 2


def modal(dof, n):
    """The model's lowest sway at E / rho = 1 (jello_model.kind's test) and its highest w: (f_sway, w_max)."""
    m = mujoco.MjModel.from_xml_string(xml(dof, n, "Euler", 1.0, 1e-3, 1e-3, rho=1.0))
    K = stiffness(m)
    mass = m.body_mass[m.dof_bodyid]
    _, P = node_grid(m)
    if m.nv <= 600:
        w2, V = eigh(K.toarray(), np.diag(mass))
        wmax2 = w2.max()
    else:
        w2, V = eigsh(K, k=16, M=diags(mass), sigma=0.0, which="LM")
        s = 1 / np.sqrt(mass)
        wmax2 = eigsh(diags(s) @ K @ diags(s), k=1, which="LA", return_eigenvectors=False)[0]
    for j in np.argsort(w2):
        if jm.kind(P, mass[::3], V[:, j].reshape(-1, 3)).startswith("sway"):
            return np.sqrt(max(w2[j], 0)) / (2 * np.pi), float(np.sqrt(wmax2))
    raise AssertionError("no sway among the lowest modes")


def tasks():
    """(method, n, k), k indexing H_DISCRETE or EULER_FRACTIONS."""
    return [(method, n, k) for method, (_, _, ns) in METHODS.items() for n in ns for k in range(3)]


def euler_step(w_max1, E, S, frac):
    """(frac of Euler's stability limit, the limit): w_max^2 h (h + 2 beta*) = 4 at E* = E S T(h),
    w_max1 being the model's highest w at E / rho = 1."""
    w = 2 * np.pi * js.F_VIDEO
    h = 1e-4
    for _ in range(20):
        T, bs = jv.symplectic_euler(w, js.ZETA_VIDEO, h)
        h = jv.h_max_euler(w_max1 * np.sqrt(E * S * T / js.RHO), bs)
    return frac * h, h

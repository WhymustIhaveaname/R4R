"""The linear modes of a MuJoCo flex about a state: K = -d qfrc_passive / d qpos by differences.

For the bending arm the passive force is linear (a constant Hessian), so K is exact; the modes
of M z'' = -K z are the spatial discretization alone, with no time step.
"""

import numpy as np
import mujoco
from scipy.linalg import eigh


def stiffness(m, d, dofs, eps=1e-7):
    """K restricted to the given qpos addresses (= dof addresses for slide joints)."""
    base = d.qpos.copy()
    K = np.zeros((len(dofs), len(dofs)))
    for j, a in enumerate(dofs):
        for sgn in (1, -1):
            d.qpos[:] = base
            d.qpos[a] += sgn * eps
            mujoco.mj_forward(m, d)
            K[:, j] -= sgn * d.qfrc_passive[dofs] / (2 * eps)
    d.qpos[:] = base
    mujoco.mj_forward(m, d)
    return 0.5 * (K + K.T)


def modes(K, masses, k=3):
    w2, V = eigh(K, np.diag(masses))
    return np.sqrt(np.clip(w2[:k], 0, None)), V[:, :k]


def w_max(m, d, iters=300, eps=1e-6, seed=0):
    """The highest frequency (rad/s) of a flex about d's state: the largest eigenvalue of M^-1 K, K the tangent of
    the passive force, by power iteration on differences of the force (every dof a slide: M is diagonal).
    Symplectic Euler without damping is stable while w_max h < 2."""
    mass = m.body_mass[m.dof_bodyid]
    base = d.qpos.copy()
    v = np.random.default_rng(seed).standard_normal(m.nv)
    lam = 0.0
    for _ in range(iters):
        v /= np.linalg.norm(v)
        f = np.zeros(m.nv)
        for s in (1, -1):
            d.qpos[:] = base + s * eps * v
            mujoco.mj_forward(m, d)
            f -= s * d.qfrc_passive / (2 * eps)
        v = f / mass
        lam, last = float(np.linalg.norm(v)), lam
        if abs(lam - last) < 1e-10 * lam:
            break
    d.qpos[:] = base
    mujoco.mj_forward(m, d)
    return float(np.sqrt(lam))

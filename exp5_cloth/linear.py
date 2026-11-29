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

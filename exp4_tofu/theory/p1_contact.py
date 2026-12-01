"""The ball press's P1 slab: its mesh and its top surface, for the statics (p1_static.py) and IPC's
press (genesis_ipc.py).
"""

import numpy as np

from theory import indentation as ind
from theory import p1


def slab_mesh(dx):
    """MuJoCo's grid of the slab on cells of dx: (vertices, tetrahedra)."""
    from engines.mujoco_sim import indent_xml
    return p1.mesh_from_mujoco(dx, indent_xml(dx, "discrete", 1e-3, ind.RADIUS, (0.02, 1.0),
                                              (0.9, 0.95, 0.001, 0.5, 2)))


def top_triangles(tets, top):
    """The faces of the tetrahedra that lie in the top face, once each."""
    faces = set()
    for t in tets:
        on = [v for v in t if top[v]]
        if len(on) == 3:
            faces.add(tuple(sorted(on)))
    return np.array(sorted(faces))


def lattice(n):
    """Barycentric coordinates of a triangle's points (i, j, k) / n, i + j + k = n."""
    return np.array([(i, j, n - i - j) for i in range(n + 1) for j in range(n + 1 - i)], float) / n

"""Newton 1.8.0's implicit MPM on the Jello cube for pluck.py: speed against accuracy.

The cube of jello_model (4.9 x 4.7 x 4.5 cm, base fixed) in pluck.py's model; pluck.configure sets
its sway in speed_accuracy_genesis (W, ZETA, E_MODEL), which this module reads.  Two knobs:

  cells  n cells a side of the cube of the same volume, dx = GM / n, as Genesis's MPM; particles of
         about dx / 2 filling the cube (newton_jello.particles), its base on a node plane, held by
         kinematic particles in the cell layer below
  h      H, as the implicit FEM

Renormalized, nothing fitted: E* and the damping time d* at which the step linearized about rest
(newton_mpm_linear.LinearNewtonMPM, the base's nodes held) sways at the model's frequency and
damping ratio (newton_jello.Theory.renormalize).  The model's sway is the continuum's lowest, along
y (calibration/sysid.py's first mode), the GT's 7.960 Hz; the two sways lie 1 to 2 % apart and
their order on Newton's grid changes with the cells, so the linearized step's sway is kept along y
(in its mirrors' parity) and its direction, its overlap with the P1 cube's, and the other sway are
recorded.
"""

import numpy as np

from engines import newton_jello as nj
from engines import newton_mpm as nm
from engines import speed_accuracy_genesis as sg

CELLS = sg.CELLS
H = (1e-3, 0.5e-3, 0.25e-3)
METHODS = ("nw_mpm",)


def tasks():
    return [(method, n, k) for method in METHODS for n in CELLS for k in range(len(H))]


def theory(n, k):
    """(theory dict, Theory) on n cells at h = H[k]: E*/E and d* for the model's sway, cached (up to an
    hour on 20 cells: each evaluation factors the step's companion pencil)."""
    import json
    from calibration import sysid
    from theory import common as c
    dx = sg.GM / n
    th = nj.Theory(dx, p=dx / 2)
    h = H[k]
    path = c.CACHE / f"nw_pluck_theory_{n}cells_{k}.json"
    if path.exists():
        return json.loads(path.read_text()), th
    kind = sysid.continuum()[0][1]                     # the GT's sway: "sway y"
    r, d, wn, z, U = th.renormalize(sg.E_MODEL, h, th.guess(kind), w=sg.W, zeta=sg.ZETA, kind=kind)
    sways = th.sways(sg.E_MODEL * r, d, h, sg.W / (2 * np.pi))
    out = {"h": h, "dx": dx, "particle_size": th.size, "n_particles": len(th.X),
           "particles_per_side": th.n.tolist(), "n_grid_nodes_free": th.L.ng, "E_ratio": r,
           "damping": {"d": d}, "f_theory": wn / (2 * np.pi), "zeta_theory": z, "sway": kind,
           "sway_check": th.check(U, kind), "sways_at_E_star": sways,
           "lowest_sway_at_E_star": min(sways, key=lambda k_: sways[k_][0])}
    c.CACHE.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1))
    return out, th


class NwModel:
    """The cube in Newton (newton_mpm.Scene) with pluck's interface: set(E_ratio, damping), start(v0),
    pos(), and scene.step()."""

    def __init__(self, th, E, h):
        import torch
        X, held, size, z0, n = nj.particles(th.dx, th.dx / 2)
        assert np.allclose(X, th.X)
        self.h, self.X = h, X
        self.corner = np.array([-nj.SIDES[0] / 2, -nj.SIDES[1] / 2, z0])     # the cube's (0, 0, 0)
        self.sim = nm.Scene(X, th.dx, h, E, nj.NU, nj.RHO, held=held, size=size)
        self.scene = self.sim
        self.X0_t = torch.as_tensor(X, dtype=torch.float64, device=self.sim.pos().device)

    def set(self, E_ratio, damping):
        self.sim.set_params(E_ratio, damping["d"])

    def start(self, v0):
        self.sim.start(v0)

    def pos(self):
        return self.sim.pos().double()

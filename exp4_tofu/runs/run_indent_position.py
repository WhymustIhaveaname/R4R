"""The ball press with the sphere's centre at different places over the mesh: is the force the same?

Genesis's five press arms, each at its press step (plot_indent.STEP): the FEM explicit at half its
stability limit, implicit and IPC at 1 ms, MPM at 0.02 dx, PBD at 0.5 h_max.  The 5 mm cells are
pressed to Brookfield's 7 mm, the 2.5 mm cells to 2.5 mm.  The offset of the sphere's centre from
the slab's top centre, in cells:

  vertex       (0, 0)       the top centre itself, where every other press sits
  edge         (0.5, 0)     the middle of a cell's edge along x
  face         (0.5, 0.5)   the centre of a cell's top face: also the middle of the diagonal that
                            cuts it into two triangles
  triangle     (1/3, 1/3)   the centroid of one of those triangles, the farthest from every vertex
                            and edge
  vertex_next  (1, 0)       the next vertex: the same as vertex but for the slab's sides, a check
  random_k     32 points uniform over the cell [0, 1)^2, the same for every arm and cell size

For MPM the cell is its grid's, and (0, 0) a grid node.

MPM's 2.5 mm cells are slower than the cutoff one offset at a time, and one leaves a GPU idle: they
run in one scene of an environment per offset (--batch, run_indent_particles.MpmIndent(offsets=)),
the cheapest per offset on AWS's L40S (g6e.xlarge).

  python runs/run_indent_position.py --count
  python runs/run_indent_position.py --task K      # a Slurm array index: one (arm, dx) and 4 offsets
  python runs/run_indent_position.py --batch       # MPM's 2.5 mm cells, every offset in one scene
"""

import sys
from pathlib import Path
import argparse
import json
import os
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))          # exp4_tofu, for its packages

from theory import common as c  # noqa: E402
from theory import indentation as ind  # noqa: E402

OUT = c.RESULTS / "indent_position"
NAMED = (("vertex", 0.0, 0.0), ("edge", 0.5, 0.0), ("face", 0.5, 0.5), ("triangle", 1 / 3, 1 / 3),
         ("vertex_next", 1.0, 0.0))
N_RANDOM = 32
SEED = 20261128
CHUNK = 4
ARMS = {0.005: ("gs_fem_explicit", "gs_fem_implicit", "gs_ipc", "gs_mpm", "gs_pbd"),
        0.0025: ("gs_fem_explicit", "gs_fem_implicit", "gs_ipc", "gs_pbd")}
BATCH = ("gs_mpm", 0.0025)


def depths(dx):
    return np.union1d(ind.DEPTHS, ind.DEEP) if dx == 0.005 else ind.DEPTHS


def offsets():
    """(name, x, y) in cells."""
    U = np.random.default_rng(SEED).random((N_RANDOM, 2))
    return list(NAMED) + [(f"random_{k:02d}", float(u[0]), float(u[1])) for k, u in enumerate(U)]


def tasks():
    """(arm, dx, [offsets]) per array index."""
    pts = offsets()
    return [(arm, dx, pts[i:i + CHUNK]) for dx, arms in ARMS.items() for arm in arms
            for i in range(0, len(pts), CHUNK)]


def step(arm, dx):
    if arm == "gs_fem_explicit":
        from runs import run_flow as rf
        return float(f"{0.5 * rf.h_max('gs_fem_explicit', dx, rf.theory_table()):.4g}")
    if arm in ("gs_fem_implicit", "gs_ipc"):
        return 1e-3
    from runs import run_indent_particles as rp
    return rp.step(arm, dx)[0]


def press(arm, dx, h, offset, D):
    """The force on the sphere (N) at the depths D."""
    if arm in ("gs_fem_explicit", "gs_fem_implicit"):
        from engines.genesis_sim import GsIndent
        return GsIndent(arm, dx, h, ind.RADIUS, offset=offset).forces(D)
    if arm == "gs_ipc":
        from engines import genesis_ipc as gi
        sim = gi.IpcIndent(dx, h, ind.RADIUS, offset=offset)
        F = sim.forces(D)[:, 1]          # the pull on the sphere, as run_ipc.py reads it
        sim.close()
        return F
    from runs import run_indent_particles as rp
    sim = rp.MpmIndent(dx, h, offset) if arm == "gs_mpm" else rp.PbdIndent(dx, h, offset)
    return sim.forces(D, timed=False)[0]


def path(arm, dx, name):
    return OUT / f"{arm}_{dx * 1e3:.3f}mm_{name}.json"


def save(arm, dx, h, name, ox, oy, D, F, seconds, **extra):
    row = {"arm": arm, "dx": dx, "h": h, "name": name, "offset_cells": [ox, oy],
           "offset_m": [ox * dx, oy * dx], "depths": D.tolist(), "force": np.asarray(F).tolist(),
           "seconds": seconds, "node": os.uname().nodename, "slurm_job": os.environ.get("SLURM_JOB_ID"), **extra}
    if arm in ("gs_mpm", "gs_pbd"):
        from runs import run_indent_particles as rp
        row["force_read"] = rp.FORCE_READ
    os.listdir(OUT.parent)     # an NFS client may cache that the directory is missing
    OUT.mkdir(parents=True, exist_ok=True)
    path(arm, dx, name).write_text(json.dumps(row, indent=1))
    print("done", path(arm, dx, name).name, f"{seconds:.0f} s", flush=True)


def run(task):
    arm, dx, pts = task
    h, D = step(arm, dx), depths(dx)
    for name, ox, oy in pts:
        if path(arm, dx, name).exists():
            continue
        t0 = time.time()
        F = press(arm, dx, h, (ox * dx, oy * dx), D)
        save(arm, dx, h, name, ox, oy, D, F, time.time() - t0)


def run_batch(arm=BATCH[0], dx=BATCH[1]):
    """The offsets not yet run, in one scene of an environment each: the same press and read."""
    from runs import run_indent_particles as rp
    import torch
    h, D = step(arm, dx), depths(dx)
    pts = [p for p in offsets() if not path(arm, dx, p[0]).exists()]
    if not pts:
        return
    t0 = time.time()
    sim = rp.MpmIndent(dx, h, offsets=[(ox * dx, oy * dx) for _, ox, oy in pts])
    F, wall = sim.forces_batch(D)
    seconds = time.time() - t0
    gpu = torch.cuda.get_device_name() if torch.cuda.is_available() else None
    for k, (name, ox, oy) in enumerate(pts):
        save(arm, dx, h, name, ox, oy, D, F[:, k], seconds, batch=len(pts), batch_wall_s=wall, gpu=gpu)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", action="store_true")
    ap.add_argument("--task", type=int)
    ap.add_argument("--batch", action="store_true")
    args = ap.parse_args()
    if args.count:
        print(len(tasks()))
    elif args.batch:
        run_batch()
    else:
        run(tasks()[args.task])


if __name__ == "__main__":
    main()

"""Every Genesis run of the lift and the drape, as subprocesses on the local GPUs.

  python runs/run_genesis.py lift | drape | compare [--gpus 0,1] [--jobs 2] [--exclude tags.txt]

compare: the drape on each mesh at kappa = D/2 and at the strip's kappa* (plots/plot_drape.py), COMPARE placements
each; the reference mesh, 5 mm, at its kappa* only, first.

Runs whose output exists, or whose tag is in --exclude (running elsewhere), are skipped; the rest start finest mesh
first, the jobs taking the GPUs in turn.
"""

import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))          # exp5_cloth, for its packages

from theory import common as C  # noqa: E402

# genesis_static.py, the lift at 10 cm: on each mesh (cells a side) kappa / (D/2) at the same mesh's statics
# (genesis_ipc_statics.kappa_statics at Z_LIFT) and 5 % either side
LIFT = {30: (0.6724, 0.7078, 0.7432), 45: (0.564, 0.5936, 0.6233), 60: (0.5112, 0.5381, 0.565),
        90: (0.4608, 0.4851, 0.5093), 120: (0.438, 0.4611, 0.4841), 180: (0.4215, 0.4437, 0.4658),
        240: (0.4142, 0.436, 0.4578)}
# the drape: on each mesh (cells a side) three kappa / (D/2) about the strip's kappa*, at each of these placements
DRAPE_KS = (0.3, 0.45, 0.65)
DRAPE = {60: range(8), 30: range(16), 24: (0, 1, 2, 3, 4, 5, 13, 14, 15), 20: range(7)}
# compare: the strip's kappa* / (D/2) on each mesh, the quadratic in dx fitted to its linear model
# (plot_drape.genesis_renormalized, which checks these)
RENORMALIZED = {60: 0.4378, 30: 0.4722, 24: 0.4907, 20: 0.5101}
COMPARE = range(1, 9)       # 8 placements: the single GPU the account's quota allows


STATIC = str(Path(__file__).resolve().parents[1] / "engines" / "genesis_static.py")


def static_runs(what):
    """The lift on a frictionless table (the heavy elastica's lying part slides), and the drape."""
    from engines import genesis_static as GT
    if what == "lift":
        return [([STATIC, "lift", "--n", str(n), "--k", str(k), "--mu", "0"],
                 GT.OUT / f"{GT.tag('lift', n, k, 0)}.json") for n, ks in LIFT.items() for k in ks]
    if what == "compare":
        nk = [(60, RENORMALIZED[60])] + [(n, k) for n in (30, 24, 20) for k in (RENORMALIZED[n], 1.0)]
        return [([STATIC, "drape", "--n", str(n), "--k", str(k), "--seed", str(seed)],
                 GT.OUT / f"{GT.tag('drape', n, k, seed=seed)}.json") for n, k in nk for seed in COMPARE]
    return [([STATIC, "drape", "--n", str(n), "--k", str(k), "--seed", str(seed)],
             GT.OUT / f"{GT.tag('drape', n, k, seed=seed)}.json") for n, seeds in DRAPE.items() for seed in seeds for k in DRAPE_KS]


def one(cmd, out, env, log):
    with open(log, "a") as f:
        f.write(" ".join(cmd) + "\n")
        f.flush()
        subprocess.run([sys.executable] + cmd, env=env, stdout=f, stderr=subprocess.STDOUT, check=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", nargs="+", choices=["lift", "drape", "compare"])
    ap.add_argument("--gpus", default="0")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--exclude", default=None)
    a = ap.parse_args()
    skip = set(open(a.exclude).read().split()) if a.exclude else set()
    runs = [(w, *r) for w in a.what for r in static_runs(w)]
    runs = [r for r in runs if not r[2].exists() and r[2].stem not in skip]
    if "compare" not in a.what:                                      # compare keeps its own order
        runs.sort(key=lambda r: int(r[1][r[1].index("--n") + 1]), reverse=True)
    gpus = a.gpus.split(",")
    print(len(runs), "runs", flush=True)
    with ThreadPoolExecutor(a.jobs) as ex:
        for i, (w, cmd, out) in enumerate(runs):
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpus[i % len(gpus)], OMP_NUM_THREADS="2")
            ex.submit(one, cmd, out, env, C.RESULTS / f"{w}.log")

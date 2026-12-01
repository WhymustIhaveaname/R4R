"""Every Genesis run of the lift and the drape, as subprocesses on the local GPUs.

  python runs/run_genesis.py lift | drape [--gpus 0,1] [--jobs 2] [--exclude tags.txt]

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

# genesis_static.py: on each mesh (cells a side) a scan of kappa / (D/2) that brackets the kappa it needs
LIFT = {30: (0.3, 0.5, 0.65, 0.8, 1.0, 1.2), 45: (0.6, 0.7, 0.8, 0.9), 60: (0.3, 0.4, 0.5, 0.6, 0.7, 0.8),
        90: (0.45, 0.5, 0.55, 0.65), 120: (0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55), 180: (0.35, 0.4, 0.45, 0.5),
        240: (0.25, 0.3, 0.35, 0.4, 0.45, 0.5)}
# the drape: on each mesh (cells a side) three kappa / (D/2) about the strip's kappa*, at each of these placements
DRAPE_KS = (0.3, 0.45, 0.65)
DRAPE = {60: range(8), 30: range(16), 24: (0, 1, 2, 3, 4, 5, 13, 14, 15), 20: range(7)}


STATIC = str(Path(__file__).resolve().parents[1] / "engines" / "genesis_static.py")


def static_runs(what):
    """The lift on a frictionless table (the heavy elastica's lying part slides), and the drape."""
    from engines import genesis_static as GT
    if what == "lift":
        return [([STATIC, "lift", "--n", str(n), "--k", str(k), "--mu", "0"],
                 GT.OUT / f"{GT.tag('lift', n, k, 0)}.json") for n, ks in LIFT.items() for k in ks]
    return [([STATIC, "drape", "--n", str(n), "--k", str(k), "--seed", str(seed)],
             GT.OUT / f"{GT.tag('drape', n, k, seed=seed)}.json") for n, seeds in DRAPE.items() for seed in seeds for k in DRAPE_KS]


def one(cmd, out, env, log):
    with open(log, "a") as f:
        f.write(" ".join(cmd) + "\n")
        f.flush()
        subprocess.run([sys.executable] + cmd, env=env, stdout=f, stderr=subprocess.STDOUT, check=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", nargs="+", choices=["lift", "drape"])
    ap.add_argument("--gpus", default="0")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--exclude", default=None)
    a = ap.parse_args()
    skip = set(open(a.exclude).read().split()) if a.exclude else set()
    runs = [(w, *r) for w in a.what for r in static_runs(w)]
    runs = [r for r in runs if not r[2].exists() and r[2].stem not in skip]
    runs.sort(key=lambda r: int(r[1][r[1].index("--n") + 1]), reverse=True)
    gpus = a.gpus.split(",")
    print(len(runs), "runs", flush=True)
    with ThreadPoolExecutor(a.jobs) as ex:
        for i, (w, cmd, out) in enumerate(runs):
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpus[i % len(gpus)], OMP_NUM_THREADS="2")
            ex.submit(one, cmd, out, env, C.RESULTS / f"{w}.log")

"""All runs of shake.py: the reference candidates and the coarse grid.  uv run python run_shake.py"""
import json
import subprocess
import sys
from multiprocessing import Pool

import common as C

OUT = C.RESULTS / "shake_mj"
RUNS = [(16, 5e-4), (16, 1e-3), (8, 5e-4), (8, 1e-3)]
RUNS += [(k, h) for k in (1, 2, 4, 8) for h in (2e-3, 5e-3, 1e-2, 2e-2)]


def one(kh):
    k, h = kh
    tag = f"grid_both_k{k}_h{h * 1e3:g}ms_D1"
    if (OUT / f"{tag}.json").exists():
        return
    subprocess.run([sys.executable, "shake.py", "--k", str(k), "--h", str(h)], check=False)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 6) as p:
        list(p.imap_unordered(one, RUNS))

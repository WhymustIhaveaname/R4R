"""Step 0a in MuJoCo: the flows of the strip's (D*, zeta*) and of the hanging sheet's modes.

  python runs/run_flow.py strip [--jobs 16]     # fits, results/flow_mj/strip_*.json
  python runs/run_flow.py hang  [--jobs 16]     # measurements, results/flow_mj/hang_*.json

Each point is one JSON file, skipped if it exists.  A point slower than 0.01x real time is not
run (the speed is measured on a short run first).
"""

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))          # exp5_cloth, for its packages

from theory import common as C  # noqa: E402

OUT = C.RESULTS / "flow_mj"
HS = (1e-3, 2e-3, 5e-3, 1e-2, 2e-2)
MESHES = ("grid", "alternating", "unstructured")


def _speed(fn, sim_time):
    t0 = time.time()
    fn()
    return sim_time / (time.time() - t0)


def strip_point(args):
    from engines import strip
    kind, arm, integ, n, h = args
    path = OUT / f"strip_{kind}_{arm}_{integ}_n{n}_h{h * 1e3:g}ms.json"
    if path.exists():
        old = json.loads(path.read_text())
        if integ != "discrete" or old.get("misfit", 1.0) < 1e-6:
            return
        # refit a point whose first fit stalled (the edge constraints make the finite-difference
        # Jacobian noisy at 1e-5): start at the theory's S T(h) with a larger step
        from theory import strip_theory
        S = json.loads((OUT / "strip_S.json").read_text())[f"{kind}_n{n}"][0]
        e, z = strip_theory.T(h)
        w0 = strip.omega_continuum()
        Dr, Z, misfit, nfev = C.fit(lambda d, zz: strip.run(kind, n, h, integrator=integ, arm=arm,
                                                            D_ratio=d, zeta=zz), w0, C.ZETA0,
                                    starts=((np.log(S * e), z),), diff_step=1e-3)
        old.update(D_ratio=Dr, zeta_star=Z, misfit=misfit, nfev=nfev, refit="from theory, diff_step 1e-3")
        path.write_text(json.dumps(old, indent=1))
        print(path.name, "refit", Dr, Z, misfit, flush=True)
        return
    w0, z0 = strip.omega_continuum(), C.ZETA0
    # speed: one tenth of a period
    n_per = strip.N_PERIODS
    strip.N_PERIODS = 0.1
    t0 = time.time()
    strip.run(kind, n, h, integrator=integ, arm=arm)
    speed = 0.1 * 2 * np.pi / w0 / (time.time() - t0)
    strip.N_PERIODS = n_per
    rec = dict(kind=kind, arm=arm, integrator=integ, n=n, dx=strip.L / n, h=h, speed=speed,
               omega0=w0, zeta0=z0)
    if speed < 0.01:
        rec["skipped"] = "slower than 0.01x real time"
    else:
        t0 = time.time()
        Dr, Z, misfit, nfev = C.fit(lambda d, z: strip.run(kind, n, h, integrator=integ, arm=arm,
                                                           D_ratio=d, zeta=z), w0, z0)
        w_n, z_n = strip.run(kind, n, h, integrator=integ, arm=arm)           # nominal
        w2, z2 = strip.run(kind, n, h, integrator=integ, arm=arm, D_ratio=Dr, zeta=Z, mode=1)
        rec.update(D_ratio=Dr, zeta_star=Z, misfit=misfit, nfev=nfev, wall=time.time() - t0,
                   nominal_omega=w_n / w0, nominal_zeta=z_n,
                   mode2_omega=w2 / strip.omega_continuum(1), mode2_zeta=z2)
    path.write_text(json.dumps(rec, indent=1))
    print(path.name, {k: (round(v, 5) if isinstance(v, float) else v) for k, v in rec.items()
                      if k in ("speed", "D_ratio", "zeta_star", "misfit", "mode2_omega")}, flush=True)


def hang_point(args):
    from engines import hang
    kind, arm, integ, n, h, mode = args
    path = OUT / f"hang_{kind}_{arm}_{integ}_n{n}_h{h * 1e3:g}ms_mode{mode + 1}.json"
    if path.exists():
        return
    w0 = hang.omega_continuum(mode)
    t0 = time.time()
    w, z = hang.run(kind, n, h, integrator=integ, arm=arm, mode=mode)
    wall = time.time() - t0
    sim = hang.SETTLE + hang.N_PERIODS * 2 * np.pi / w0
    rec = dict(kind=kind, arm=arm, integrator=integ, n=n, dx=hang.L / n, h=h, mode=mode + 1,
               omega0=w0, omega=w / w0, zeta=z, speed=sim / wall)
    path.write_text(json.dumps(rec, indent=1))
    print(path.name, round(w / w0, 5), round(z, 5), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["strip", "hang"])
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--index", type=int, default=None, help="run only this task (a slurm array index)")
    ap.add_argument("--count", action="store_true", help="print the number of tasks")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.what == "strip":
        tasks = [(k, arm, "discrete", n, h) for n in (5, 10, 20, 40) for k in MESHES
                 for arm in ("bend", "both") for h in HS]
        tasks += [(k, "bend", "Euler", n, h) for n in (5, 10) for k in MESHES
                  for h in (1e-4, 2e-4, 5e-4, 1e-3)]
        fn = strip_point
    else:
        tasks = [(k, arm, "discrete", n, h, mode) for n in (5, 10, 20, 40) for k in ("grid", "unstructured")
                 for arm in ("stretch", "chain") for h in HS for mode in range(3)]
        fn = hang_point
    # the largest first, so the pool does not end on a long tail
    tasks.sort(key=lambda t: -t[3])
    if a.count:
        print(len(tasks))
        raise SystemExit
    if a.index is not None:
        fn(tasks[a.index])
        raise SystemExit
    with Pool(a.jobs) as p:
        list(p.imap_unordered(fn, tasks))

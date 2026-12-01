"""The hanging sheet in Genesis's PBD cloth on the (h, dx) grid: the chain's swing modes 1 to 3, bending off.

Per point (dx = particle_size, h = substep, n_s stretch sweeps, stretch relaxation r_s; stretch compliance 0, the
stiffest): Genesis settles to its own equilibrium (heavy-ball, genesis_pbd_cloth.Hang.settle), then each mode
starts from the chain's shape and is read as hang.py reads MuJoCo.  The theory (genesis_pbd_theory.HangTheory) is
the out-of-plane step linearized about that equilibrium: the same run through it, and the eigenmode of the step
nearest each chain mode (its frequency and damping, free of the projection's mixing).

  python runs/genesis_pbd_hang.py --count
  python runs/genesis_pbd_hang.py --task i
  python runs/genesis_pbd_hang.py --merge
  python runs/genesis_pbd_hang.py --checks     # collisions at equilibrium; PBD's linear range in amplitude
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))          # exp5_cloth, for its packages

from engines import genesis_pbd_cloth as G  # noqa: E402
from theory import genesis_pbd_theory as T  # noqa: E402

DXS = (0.08, 0.04, 0.02, 0.01)
HS = (10e-3, 5e-3, 2e-3, 1e-3, 5e-4, 2e-4, 1e-4)
KNOBS = ((4, 0.3), (16, 0.3), (64, 0.3))
PARTS = G.RESULTS / "hang_parts"
MIN_RTF = 0.01


def tasks():
    out = [(dx, h, 4, 0.3) for dx in DXS for h in HS]
    out += [(dx, h, n_s, r) for dx in (0.04, 0.02) for h in (10e-3, 2e-3) for n_s, r in KNOBS[1:]]
    return out


def run_task(i):
    dx, h, n_s, r_s = tasks()[i]
    out = PARTS / f"dx{dx * 1e3:.0f}mm_h{h * 1e6:.0f}us_ns{n_s}_r{r_s:.2f}.json"
    if out.exists():
        return out.name
    t0 = time.time()
    cl = G.Hang(dx, h, n_stretch=n_s, stretch_relaxation=r_s)
    row = dict(dx=dx, h=h, n_s=n_s, r_s=r_s, n_particles=len(cl.X), n_free=int(cl.free.sum()), mass=cl.mass,
               edge_mean=float(cl.edge_len.mean()), edge_std=float(cl.edge_len.std()))
    row["settle"] = cl.settle()
    row.update(cl.stretch())
    print(f"dx {dx * 1e3:.0f} mm h {h * 1e3:.2f} ms n_s {n_s} r {r_s}: N {len(cl.X)}, settle {row['settle']}, "
          f"length {row['length_ratio']:.5f}", flush=True)
    if not np.isfinite(row["settle"]["vmax"]):
        row["diverged"] = True
    else:
        th = T.HangTheory(cl, n_s=n_s, r=r_s)
        row["fixed_point_error"] = th.fixed_point_error
        eig = th.chain_modes()
        row["modes"] = []
        for mode in range(3):
            g = cl.run(mode)
            s = th.simulate(mode)
            m = dict(mode=mode + 1, omega_ratio=g["omega_ratio"], zeta=g["zeta"], rtf=g["rtf"],
                     theory=dict(omega_ratio=s["omega_ratio"], zeta=s["zeta"]), eig=eig[mode])
            row["modes"].append(m)
            print(f"  mode {mode + 1}: omega/omega0 {g['omega_ratio']:.5f} zeta {g['zeta']:.5f} (theory "
                  f"{s['omega_ratio']:.5f} {s['zeta']:.5f}; eigenmode {eig[mode].get('omega_ratio', np.nan):.5f} "
                  f"{eig[mode].get('zeta', np.nan):.5f}, overlap {eig[mode]['overlap']:.3f}) rtf {g['rtf']:.3f}",
                  flush=True)
            if g["rtf"] < MIN_RTF:
                row["slow"] = True
    row["seconds"] = time.time() - t0
    PARTS.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(row, indent=1, default=float))
    return out.name


def collision_pairs(x, X, ps, free):
    """Pairs Genesis's particle collision acts on at the state x (pbd_solver.py:766-769): closer than particle_size
    now, farther at rest; at least one free.  At equilibrium x is the state after the stretch sweeps, which the
    collisions then move back to x_eq: a nonzero fixed-point error of the stretch-only step."""
    from scipy.spatial import cKDTree
    pairs = np.array(sorted(cKDTree(x).query_pairs(ps)))
    if not len(pairs):
        return 0
    rest = np.linalg.norm(X[pairs[:, 0]] - X[pairs[:, 1]], axis=1)
    return int(((rest > ps) & (free[pairs[:, 0]] | free[pairs[:, 1]])).sum())


def checks():
    """Per grid point: the pairs in collision at Genesis's equilibrium (where the stretch-only theory misses a
    constraint), and at a few points the modes at 1e-5 m against 1e-3 m (PBD's linear range)."""
    out = dict(collisions=[], amplitude=[])
    for dx, h, n_s, r_s in tasks():
        cl = G.Hang(dx, h, n_stretch=n_s, stretch_relaxation=r_s)
        cl.settle()
        th = T.HangTheory(cl, n_s=n_s, r=r_s)
        n = collision_pairs(th.x_swept, cl.X, dx, cl.free)
        C = np.linalg.norm(cl.x_eq[cl.edges[:, 0]] - cl.x_eq[cl.edges[:, 1]], axis=1) - cl.edge_len
        moving = cl.free[cl.edges[:, 0]] | cl.free[cl.edges[:, 1]]
        p = np.linalg.eigvals(th.Q.toarray())
        out["collisions"].append(dict(dx=dx, h=h, n_s=n_s, r_s=r_s, pairs=n, fixed_point_error=th.fixed_point_error,
                                      compressed_edges=int((C[moving] < 0).sum()), edges=int(moving.sum()),
                                      C_min=float(C[moving].min()), C_max=float(C[moving].max()),
                                      p_max=float(p.real.max()), p_min=float(p.real.min())))
        print(f"dx {dx * 1e3:.0f} mm h {h * 1e3:.2f} ms n_s {n_s}: {n} pairs in collision, fixed point error "
              f"{th.fixed_point_error:.2e}, {(C[moving] < 0).sum()} of {moving.sum()} edges compressed, "
              f"Q eigenvalues in [{p.real.min():.6f}, {p.real.max():.6f}]", flush=True)
        if n_s == 4 and dx in (0.04, 0.02) and h in (1e-3, 1e-4):
            for amp in (1e-5, 1e-3):
                for mode in range(3):
                    g = cl.run(mode, amp=amp)
                    s = th.simulate(mode, amp=amp)
                    out["amplitude"].append(dict(dx=dx, h=h, amp=amp, mode=mode + 1, omega_ratio=g["omega_ratio"],
                                                 zeta=g["zeta"], theory_omega_ratio=s["omega_ratio"],
                                                 theory_zeta=s["zeta"]))
                    print(f"   amp {amp:.0e} mode {mode + 1}: {g['omega_ratio']:.5f} {g['zeta']:.5f} (theory "
                          f"{s['omega_ratio']:.5f} {s['zeta']:.5f})", flush=True)
    (G.RESULTS / "hang_checks.json").write_text(json.dumps(out, indent=1, default=float))


def merge():
    rows = [json.loads(p.read_text()) for p in sorted(PARTS.glob("*.json"))]
    rows.sort(key=lambda r: (r["n_s"], -r["dx"], -r["h"]))
    (G.RESULTS / "hang.json").write_text(json.dumps(rows, indent=1))
    print("merged", len(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", type=int)
    ap.add_argument("--count", action="store_true")
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--checks", action="store_true")
    args = ap.parse_args()
    if args.count:
        print(len(tasks()))
    elif args.merge:
        merge()
    elif args.checks:
        checks()
    elif args.task is not None:
        print("done", run_task(args.task), flush=True)

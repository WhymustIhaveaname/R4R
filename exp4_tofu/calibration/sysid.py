"""System identification of the Jello cube from its video: E and Rayleigh damping (alpha, beta).

The model is jello_model's cube (4.9 x 4.7 x 4.5 cm, base fixed, homogeneous, nu = NU, rho = RHO);
its continuum modes are p2.py's, on 10 and 12 graded cells a side, extrapolated in h^2 (how they
converge there), at E / rho = 1.  The video is one clip, top_front_pluck (the clips disagree: the
twist clip's modes are 3.5 % above the plucks'), its modes read as video_modes.py reads them:
the strongest components of the optical flow, a matrix pencil.

  1. The video's modes: weight above WEIGHT, zeta below 0.1, above 1 Hz (drift and noise out).
  2. Each to a continuum mode, one to one, the least total log mismatch at a common scale, the
     scale fitted to the pairs' frequencies, until the pairing stops changing; a mode with no continuum mode within MATCH is left out.
  3. E: least squares on the log frequencies of the pairs (f ~ sqrt(E)).
  4. alpha, beta: least squares on the relative errors of the pairs' damping ratios,
     zeta = alpha / (2 w) + beta w / 2, w the video's.

  python calibration/sysid.py      # writes results/sysid.json
"""

import sys
from pathlib import Path
import json

import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))          # exp4_tofu, for its packages

from theory import common as c  # noqa: E402
from theory import p2  # noqa: E402
from calibration import video_modes as vm  # noqa: E402

CLIP = "top_front_pluck"
ROOT = "/data/datasets/vvt_jello_cube"
NU, RHO = 0.45, 1080.0
WEIGHT, MATCH = 0.02, 0.05
K = 16
OUT = c.RESULTS / "sysid.json"


def continuum(k=K, cells=(10, 12)):
    """[(f at E / rho = 1, kind)] of the k lowest modes, extrapolated in h^2 from p2.modes on two
    graded grids; cached."""
    path = c.CACHE / f"jello_continuum_p2_{cells[0]}_{cells[1]}_{k}.json"
    if path.exists():
        return [tuple(x) for x in json.loads(path.read_text())]
    fa = p2.modes(cells[0], NU, k=k)[0]
    fb, phi, X, _, _, M = p2.modes(cells[1], NU, k=k)
    f = (cells[1] ** 2 * fb - cells[0] ** 2 * fa) / (cells[1] ** 2 - cells[0] ** 2)
    out = [(float(x), kd) for x, kd in zip(f, p2.kind(X, phi, M))]
    path.write_text(json.dumps(out))
    return out


def video():
    d = np.load(f"{ROOT}/{CLIP}/motion.npz")
    f, z, w = vm.modes(d["xy"], float(d["dt"]), int(d["start"]))
    keep = (w > WEIGHT) & (z < 0.1) & (f > 1.0)
    return [(float(a), float(b), float(x)) for a, b, x in zip(f[keep], z[keep], w[keep])]


def pair(vid, cont):
    """(scale, [(video index, continuum index)]): one to one, the least total log mismatch at a common
    scale, among the video modes with a continuum mode within MATCH (one without would take another's)."""
    fv = np.array([m[0] for m in vid])
    fc = np.array([m[0] for m in cont])
    scale = fv[0] / fc[0]                      # the strongest video mode to the lowest continuum one
    for _ in range(20):
        cost = np.abs(np.log(np.outer(1 / fv, fc * scale)))
        near = np.flatnonzero(cost.min(1) < np.log(1 + MATCH))
        rows, cols = linear_sum_assignment(cost[near])
        pairs = sorted((int(near[i]), int(j)) for i, j in zip(rows, cols) if cost[near[i], j] < np.log(1 + MATCH))
        new = float(np.exp(np.mean([np.log(fv[i] / fc[j]) for i, j in pairs])))
        if abs(new / scale - 1) < 1e-12:
            break
        scale = new
    return scale, pairs


def main():
    cont, vid = continuum(), video()
    scale, pairs = pair(vid, cont)
    E = RHO * scale ** 2                       # f = C sqrt(E / rho)
    w = np.array([2 * np.pi * vid[i][0] for i, _ in pairs])
    z = np.array([vid[i][1] for i, _ in pairs])
    A = np.stack([1 / (2 * w), w / 2], 1) / z[:, None]
    alpha, beta = np.linalg.lstsq(A, np.ones(len(z)), rcond=None)[0]
    rows = []
    for (i, j), wi, zi in zip(pairs, w, z):
        fm = cont[j][0] * scale
        zm = alpha / (2 * wi) + beta * wi / 2
        rows.append({"f_video": vid[i][0], "zeta_video": zi, "weight": vid[i][2], "mode": j, "kind": cont[j][1],
                     "f_model": fm, "f_error_pct": 100 * (fm / vid[i][0] - 1),
                     "zeta_model": zm, "zeta_error_pct": 100 * (zm / zi - 1)})
    unpaired = [vid[i] for i in range(len(vid)) if i not in {p[0] for p in pairs}]
    out = {"clip": CLIP, "nu": NU, "rho": RHO, "E": E, "alpha": float(alpha), "beta": float(beta),
           "f_rms_error_pct": float(np.sqrt(np.mean([r["f_error_pct"] ** 2 for r in rows]))),
           "zeta_rms_error_pct": float(np.sqrt(np.mean([r["zeta_error_pct"] ** 2 for r in rows]))),
           "pairs": rows, "unpaired_video_modes": unpaired,
           "continuum_modes_Erho1": cont}
    OUT.write_text(json.dumps(out, indent=1))
    print(f"E {E:.1f} Pa, alpha {alpha:.4g} 1/s, beta {beta:.4g} s; "
          f"f RMS error {out['f_rms_error_pct']:.2f} %, zeta RMS error {out['zeta_rms_error_pct']:.1f} %")
    for r in rows:
        print(f"  video {r['f_video']:7.3f} Hz zeta {r['zeta_video']:.4f}  ->  mode {r['mode']:2d} {r['kind']:8s} "
              f"{r['f_model']:7.3f} Hz ({r['f_error_pct']:+.2f} %)  zeta {r['zeta_model']:.4f} ({r['zeta_error_pct']:+.1f} %)")
    for f, zz, wt in unpaired:
        print(f"  unpaired: {f:.3f} Hz zeta {zz:.4f} weight {wt:.3f}")


if __name__ == "__main__":
    main()

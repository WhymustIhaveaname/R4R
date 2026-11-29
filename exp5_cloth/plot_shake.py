"""Step 0a, the large motion: every run of shake.py, by a statistic that converges.

The shake is chaotic, so the marker-by-marker distance between two runs stops at a floor that
does not shrink with h.  The statistic here is the bottom edge's RMS speed over the take (markers
16 to 20): it measures how much the cloth swings, and the numerical damping lowers it.  The
pointwise RMS distance to the finest run is kept in the summary for comparison.

  uv run python plot_shake.py      # results/fig_shake_mj.{png,pdf}, results/shake_mj/summary.json
"""

import glob
import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))
import figures as F  # noqa: E402

import common as C  # noqa: E402

OUT = C.RESULTS / "shake_mj"
REF = "grid_both_k16_h0.5ms_D1"


def load(tag):
    z = np.load(OUT / f"{tag}.npz")
    return z["t"], z["x"], json.loads((OUT / f"{tag}.json").read_text())


def bottom_speed(t, x):
    v = np.diff(x[:, 15:20], axis=0) / np.diff(t)[:, None, None]
    return float(np.sqrt(np.nanmean(np.sum(v**2, axis=2))))


def distance(x, ref):
    return float(np.sqrt(np.nanmean(np.sum((x - ref) ** 2, axis=2))))


if __name__ == "__main__":
    _, xr, _ = load(REF)
    rows = []
    for f in sorted(glob.glob(str(OUT / "grid_both_k*_D1.npz"))):
        tag = os.path.basename(f)[:-4]
        t, x, info = load(tag)
        rows.append(dict(tag=tag, k=info["k"], dx=info["dx"], h=info["h"], speed=info["speed"],
                         bottom_rms_speed=bottom_speed(t, x), distance_to_finest=distance(x, xr)))
    for tag in ("grid_both_k4_h2ms_D0.5", "grid_both_k4_h2ms_D2"):
        if (OUT / f"{tag}.npz").exists():
            t, x, info = load(tag)
            _, x1, _ = load("grid_both_k4_h2ms_D1")
            rows.append(dict(tag=tag, k=4, dx=info["dx"], h=info["h"], D_ratio=info["D_ratio"],
                             bottom_rms_speed=bottom_speed(t, x), distance_to_D1=distance(x, x1)))
    (OUT / "summary.json").write_text(json.dumps(rows, indent=1))
    for r in rows:
        print(r["tag"], {k: round(v, 4) for k, v in r.items() if isinstance(v, float)})
    F.use_house_style()
    fig, ax = plt.subplots(figsize=(5.8, 3.9))
    cols = {1: F.MEASURED, 2: F.RENORM, 4: F.IDENT, 8: F.INK2, 16: "#8a5cc2"}
    for k, col in cols.items():
        sel = sorted([r for r in rows if r["k"] == k and "D_ratio" not in r and r["h"] <= 5e-3],
                     key=lambda r: r["h"])
        if sel:
            ax.plot([r["h"] * 1e3 for r in sel], [r["bottom_rms_speed"] for r in sel], "o", color=col,
                    mfc="none", ms=8, label=f"dx {sel[0]['dx'] * 100:.1f} cm")
    ax.set_xlabel("h (ms)")
    ax.set_ylabel("bottom edge's RMS speed (m/s)")
    ax.set_title("the swing that the step damps away", fontsize=10)
    F.style(ax)
    ax.legend(fontsize=8, frameon=False)
    fig.text(0.01, 0.005, "Coltraro's polyester A2, shaken on a hanger, 14 s; MuJoCo 4.0.0, discrete.",
             fontsize=7, color=F.INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(C.RESULTS / f"fig_shake_mj.{ext}", dpi=200)

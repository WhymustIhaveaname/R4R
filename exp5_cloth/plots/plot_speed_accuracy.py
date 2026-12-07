"""Accuracy against cost on the hanging sheet (swing.py): one line per method.

Each run is one (method, cells along the sheet's 40 cm, step), renormalized, nothing fitted, started at
the GT's start velocity; x its wall time per simulated second on one GPU, y its position error against the
GT (swing.error).  Every run is drawn, faint; a method's line is its Pareto front, at each wall time the
smallest error of its runs at that wall time or less, runs above TOP left out.  A marker's size is the run's cell, dx = 40 cm /
cells, its diameter linear in log dx.  A run above TOP is drawn on the top edge.  Runs cut (slower than
1/100 of real time) or failed are not drawn.  MuJoCo's methods with their masses lumped by area.  MJWarp's
trilinear has no D* (README 2.4), so its runs are not renormalized, as its label says.  Genesis twice: kappa the
same on every edge, and by edge (the diagonals half the axis edges', its front dashed).  A method with no run to draw
is named in the caption instead.

  python plots/plot_speed_accuracy.py
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

sys.path[:0] = [str(p) for p in Path(__file__).resolve().parents[1:3]]  # exp5_cloth (its packages), the repository (figures.py)

from theory import common as C  # noqa: E402
from engines import hang  # noqa: E402
from figures import INK2, clear_legends, style, use_house_style  # noqa: E402

DATA = C.RESULTS / "swing"
# colour by engine; marker by method, as experiment 4's: the square, backward Euler on linear elements; the circle,
# symplectic Euler on them; the triangle, trilinear; the diamond, Genesis's IPC
ENGINE = {"mujoco": "#2a78d6", "genesis": "#eb6834"}
GRID = "h  20, 10, 5, 2, 1, 0.5, 0.25 ms"    # the steps tried on each mesh (swing.HS)
METHODS = {   # name: (label, engine, marker, steps), the README's five methods in its order
    "mjw_membrane_lumped": ("MJWarp flex, discrete", "mujoco", "s", GRID),
    "mjw_euler_lumped": ("MJWarp flex, Euler", "mujoco", "o", "h  0.9, 0.5, 0.25 \N{MULTIPLICATION SIGN} limit"),
    "mjw_edge_lumped": ("MJWarp flex, edge equality", "mujoco", "v", GRID),
    "mjw_trilinear_lumped": ("MJWarp flex, trilinear, not renormalized", "mujoco", "^", GRID),
    "gs_ipc": ("Genesis FEM cloth, IPC", "genesis", "D", GRID),
    "gs_ipc_beta": (r"Genesis FEM cloth, IPC, $\kappa$ by edge", "genesis", "d", GRID),   # the diagonals half the axis edges'
}
DASHED = {"gs_ipc_beta"}          # its front dashed: the same engine as gs_ipc
TOP = 100.0   # %, the y axis's top
LENGTH = 1e3 * hang.L   # mm


def load(drawn=True):
    rows = [json.loads(p.read_text()) for p in sorted(DATA.glob("*.json")) if not p.name.startswith("check_")]
    rows = [r for r in rows if r.get("method") in METHODS]
    if not drawn:
        return rows
    return [r for r in rows if not r.get("failed") and not r.get("cut") and np.isfinite(r.get("error", np.nan))]


def front(points):
    """(x, y, ...) points -> those no cheaper point beats: the best y reached at each x or less."""
    out = []
    for pt in sorted(points):
        if not out or pt[1] < out[-1][1]:
            out.append(pt)
    return out


def main():
    use_house_style()
    rows, tried = load(), load(drawn=False)
    for r in sorted(tried, key=lambda r: (r["method"], r["cells"], r["k"])):
        if r.get("failed") or r.get("cut"):                    # not drawn: say which and why
            print(f"left out: {r['method']} {r['cells']} cells, k {r['k']}: "
                  + (f"failed, {r['failed'][:80]}" if r.get("failed") else f"cut, {r['sim_s'] / r['wall_s']:.3g} of real time"))
    gpu = {r["gpu"] for r in rows}
    assert len(gpu) == 1, f"runs of more than one GPU type: {gpu}"
    nodes = sorted({r["node"] for r in rows}, key=lambda n: -sum(r["node"] == n for r in rows))
    meshes = sorted({r["cells"] for r in rows})          # the meshes run, each one a size
    handles = []

    def size(dx):
        """A marker's area (points^2) for a cell of dx mm: its diameter 4 on the finest mesh, 13 on the coarsest."""
        fine, coarse = LENGTH / meshes[-1], LENGTH / meshes[0]
        return (4 + 9 * np.log(np.asarray(dx) / fine) / np.log(coarse / fine)) ** 2

    fig, ax = plt.subplots(figsize=(10.0, 6.0))
    style(ax)
    ax.set_xscale("log")
    ax.set_yscale("log")
    none = []                                            # the methods with no run to draw
    for name, (label, engine, marker, steps) in METHODS.items():
        pts = [(1 / r["speed"], 100 * r["error"], LENGTH / r["cells"]) for r in rows if r["method"] == name]
        if not pts:
            none.append(label)
            continue
        colour = ENGINE[engine]
        # the label says whether the method's runs are renormalized
        assert all(("not_renormalized" in r) == ("not renormalized" in label) for r in rows if r["method"] == name), name
        x, y, dx = np.array(pts).T
        ax.scatter(x, np.minimum(y, TOP), s=size(dx), marker=marker, color=colour, alpha=0.3, edgecolors="none",
                   zorder=2, clip_on=False)
        kept = [pt for pt in pts if pt[1] <= TOP]          # a run above TOP is on no front
        if kept:
            fx, fy, fdx = np.array(front(kept)).T
            ax.plot(fx, fy, "--" if name in DASHED else "-", color=colour, lw=2, zorder=3)
            ax.scatter(fx, fy, s=size(fdx), marker=marker, color=colour, edgecolors="white", linewidths=1.0, zorder=4)
        # an MJWarp method's solver, the faster of its two (swing.SOLVER)
        solver = {r["solver"] for r in rows if r["method"] == name and r.get("solver")}
        assert len(solver) < 2, f"{name}: rows of more than one solver"
        if "limit" in steps:                             # the steps scale with the mesh: their range, as experiment 4's
            h = [1e3 * r["h_s"] for r in tried if r["method"] == name and r.get("h_s")]
            steps += f": {max(h):.2g}\N{EN DASH}{min(h):.2g} ms"
        handles.append(Line2D([], [], ls="--" if name in DASHED else "none", lw=1.5, marker=marker, ms=8, color=colour,
                              mec="white", mfc=colour, mew=1.0,
                              label=f"{label}\n{steps}" + "".join(f"; {x}" for x in solver)))
    plain = FuncFormatter(lambda v, _: f"{v:g}")
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(plain)
    ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: f"{v:g}" if f"{v:.0e}"[0] in "25" else ""))
    ax.tick_params(axis="y", which="minor", labelsize=8)
    ax.set_ylim(top=TOP)
    ax.annotate("better", xy=(0.03, 0.03), xytext=(0.13, 0.13), xycoords="axes fraction", textcoords="axes fraction",
                ha="left", va="bottom", fontsize=10, color=INK2,
                arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.5, mutation_scale=14, shrinkA=2, shrinkB=0))
    ax.set_xlabel("wall time / simulated time")
    ax.set_ylabel("position error (%)")
    ax.add_artist(ax.legend(
        handles=[Line2D([], [], ls="none", marker="o", ms=float(np.sqrt(size(LENGTH / n))), color="#9a9a9a", mec="none",
                        label=f"{n:>2d}   {LENGTH / n:.3g} mm") for n in meshes],
        title="cells along 40 cm   \N{GREEK CAPITAL LETTER DELTA}x", title_fontsize=8.5, frameon=False,
        loc="lower left", bbox_to_anchor=(1.01, -0.02), labelspacing=0.55, alignment="left", ncol=2,
        columnspacing=1.2, prop={"family": "monospace", "size": 8.5}))
    # the methods' legend last, the axes' own: the wider one, which tight_layout makes room for (as experiment 4's)
    ax.legend(handles=handles, frameon=False, fontsize=8.5, loc="upper left", bbox_to_anchor=(1.01, 1.02),
              labelspacing=0.7)
    where = (f"one {gpu.pop()}" if len(nodes) == 1 else f"an {gpu.pop()} on each of {len(nodes)} machines ("
             + ", ".join(str(sum(r["node"] == n for r in rows)) for n in nodes) + " runs), one run at a time")
    lines = [f"Hanging sheet, {where}.  Line: each method's Pareto front.",
             f"Faint: every run that finished, {len(rows)} of the {len(tried)} tried (the others cut, slower than 1/100 "
             "of real time, or failed)."
             + ("  On the top edge: runs above 100%, on no front." if any(100 * r["error"] > TOP for r in rows) else ""),
             "Position error (%): the out-of-plane displacement against the continuum's, relative L2."
             + ("  h: limit, Euler's stability limit." if any("limit" in h.get_label() for h in handles) else "")]
    if none:
        lines.append(f"No run to draw: {', '.join(none)} (every run failed or was cut).")
    fig.text(0.5, 0.01, "\n".join(lines), ha="center", fontsize=8.5, color=INK2, linespacing=1.4)
    fig.tight_layout(rect=(0, 0.027 * len(lines), 1, 1))
    clear_legends(fig)
    for e in ("png", "pdf"):
        fig.savefig(C.RESULTS / f"fig_speed_accuracy.{e}", dpi=200)
    plt.close(fig)
    print("wrote", C.RESULTS / "fig_speed_accuracy.png", len(rows), "points")


if __name__ == "__main__":
    main()

"""Accuracy against cost on the hanging sheet (swing.py): one line per method.

Each run is one (method, cells along the sheet's 40 cm, step), renormalized, nothing fitted, started at
the GT's start velocity; x its wall time per simulated second on one GPU, y its position error against the
GT (swing.error).  Every run is drawn, faint; a method's line is its Pareto front, at each wall time the
smallest error of its runs at that wall time or less.  A marker's size is the run's cell, dx = 40 cm /
cells, its diameter linear in log dx.  A run above TOP is drawn on the top edge.  Runs cut (slower than
1/100 of real time) or failed are not drawn.  MuJoCo's methods come twice: hollow, with flexcomp's equal
vertex masses; filled, with the masses lumped by area.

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
# colour by engine; marker by method: the square and the diamond as experiment 4's backward Euler on linear
# elements in MuJoCo and Genesis's IPC; hollow, MuJoCo's equal vertex masses, filled, masses lumped by area
ENGINE = {"mujoco": "#2a78d6", "genesis": "#eb6834"}
STEPS = "h  4, 2, 1, 0.5, 0.25 ms"    # the steps tried on each mesh, every method's
# what swing.py --solvers found (results/swing/check_solver_*.json): why each MJWarp method has the solver it has
SOLVERS = ("MJWarp's elastic membrane by CG: Newton gives the same error 4 to 7 times slower on 40 cells and does not fit 64 and 80.",
           "Its edge equalities by Newton: CG is 5 times slower on 20 cells, its error 8% larger.")
METHODS = {   # name: (label, engine, marker, filled), the README's order
    "mjw_membrane": ("MJWarp flex, discrete", "mujoco", "s", False),
    "mjw_membrane_lumped": ("MJWarp flex, discrete\n+ area-lumped masses", "mujoco", "s", True),
    "mjw_edge": ("MJWarp flex, edge equality", "mujoco", "v", False),
    "mjw_edge_lumped": ("MJWarp flex, edge equality\n+ area-lumped masses", "mujoco", "v", True),
    "gs_ipc": ("Genesis FEM cloth, IPC", "genesis", "D", True),
}
TOP = 100.0   # %, the y axis's top
LENGTH = 1e3 * hang.L   # mm


def load(drawn=True):
    rows = [json.loads(p.read_text()) for p in sorted(DATA.glob("*.json"))]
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
    rows = load()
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
    for name, (label, engine, marker, filled) in METHODS.items():
        pts = [(1 / r["speed"], 100 * r["error"], LENGTH / r["cells"]) for r in rows if r["method"] == name]
        if not pts:
            continue
        colour = ENGINE[engine]
        x, y, dx = np.array(pts).T
        fx, fy, fdx = np.array(front(pts)).T
        if filled:
            ax.scatter(x, np.minimum(y, TOP), s=size(dx), marker=marker, color=colour, alpha=0.3, edgecolors="none",
                       zorder=2, clip_on=False)
            ax.plot(fx, fy, "-", color=colour, lw=2, zorder=3)
            ax.scatter(fx, fy, s=size(fdx), marker=marker, color=colour, edgecolors="white", linewidths=1.0, zorder=4)
        else:
            ax.scatter(x, np.minimum(y, TOP), s=size(dx), marker=marker, facecolors="none", edgecolors=colour, alpha=0.3,
                       linewidths=1.0, zorder=2, clip_on=False)
            ax.plot(fx, fy, "-", color=colour, lw=1.2, zorder=3)
            ax.scatter(fx, fy, s=size(fdx), marker=marker, facecolors="white", edgecolors=colour, linewidths=1.3, zorder=4)
        # an MJWarp method's solver, the faster of its two (swing.SOLVER)
        solver = {r["solver"] for r in rows if r["method"] == name} if engine == "mujoco" else set()
        assert len(solver) < 2, f"{name}: rows of more than one solver"
        handles.append(Line2D([], [], ls="none", marker=marker, ms=8, color=colour, mec="white" if filled else colour,
                              mfc=colour if filled else "white", mew=1.0 if filled else 1.3,
                              label=f"{label}\n{STEPS}" + "".join(f"; {x}" for x in solver)))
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
    ax.add_artist(ax.legend(handles=handles, frameon=False, fontsize=8.5, loc="upper left", bbox_to_anchor=(1.01, 1.02),
                            labelspacing=0.7))
    # the sizes' legend last, the axes' own: the wider one, which tight_layout makes room for
    ax.legend(handles=[Line2D([], [], ls="none", marker="o", ms=float(np.sqrt(size(LENGTH / n))), color="#9a9a9a", mec="none",
                              label=f"{n:>2d}   {LENGTH / n:.3g} mm") for n in meshes],
              title="cells along 40 cm   \N{GREEK CAPITAL LETTER DELTA}x", title_fontsize=8.5, frameon=False,
              loc="lower left", bbox_to_anchor=(1.01, -0.02), labelspacing=0.55, alignment="left", ncol=2,
              columnspacing=1.2, prop={"family": "monospace", "size": 8.5})
    gpu = sorted({r.get("gpu", "?") for r in rows})
    tried = load(drawn=False)
    cut, failed = [r for r in tried if r.get("cut")], [r for r in tried if r.get("failed")]
    whose = ", ".join(sorted({METHODS[r["method"]][0].split(",")[0] for r in cut + failed}))
    lines = [f"Hanging sheet, 20 x 40 cm, one {', '.join(gpu)}.  Faint: every run (cells along its 40 cm, step).",
             "Line: each method's Pareto front, the smallest error at that wall time or less."
             + ("  On the top edge: the runs above 100%." if any(100 * r["error"] > TOP for r in rows) else ""),
             "Hollow: flexcomp's equal vertex masses.  Error: against the continuum sheet's modes, over three swing periods."]
    lines += [SOLVERS[0], SOLVERS[1] + (f"  Not drawn: {len(cut)} runs slower than 1/100 of real time, {len(failed)} failed "
                                        f"({whose})." if cut or failed else "")]
    fig.text(0.5, 0.01, "\n".join(lines), ha="center", fontsize=8.5, color=INK2, linespacing=1.4)
    fig.tight_layout(rect=(0, 0.027 * len(lines), 1, 1))
    clear_legends(fig)
    for e in ("png", "pdf"):
        fig.savefig(C.RESULTS / f"fig_speed_accuracy.{e}", dpi=200)
    plt.close(fig)
    print("wrote", C.RESULTS / "fig_speed_accuracy.png", len(rows), "points")


if __name__ == "__main__":
    main()

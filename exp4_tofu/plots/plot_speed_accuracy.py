"""Accuracy against cost on the Jello cube (pluck.py): one line per method.

Each run is one (method, cells per side, step), renormalized, nothing fitted, started at the GT's
start velocity; x its wall time per simulated second on one GPU, y its position error against the
GT (pluck.error).  Every run is drawn, faint; a method's line is its Pareto front, at each wall
time the smallest error of its runs at that wall time or less.  A marker's size is the run's cell,
dx = GM / cells (GM the side of the cube of the Jello's volume), its diameter linear in log dx.  A
run above TOP (diverged) is drawn on the top edge.  Runs cut (slower than 1/100 of real time) or
failed are not drawn.  MuJoCo's quadratic flex is not here: MJWarp does not have it.

  python plots/plot_speed_accuracy.py
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

sys.path[:0] = [str(p) for p in Path(__file__).resolve().parents[1:3]]  # exp4_tofu (its packages), the repository (figures.py)

from theory import common as c  # noqa: E402
from figures import INK2, clear_legends, style, use_house_style  # noqa: E402

DATA = c.RESULTS / "pluck"
# colour by engine; marker by method, shared by the engines' like methods: a circle for
# symplectic Euler on linear tetrahedra, a square for backward Euler on them, a plus for MPM
ENGINE = {"mujoco": "#2a78d6", "genesis": "#eb6834", "newton": "#1baf7a"}
METHODS = {   # name: (label, engine, marker), the README's order
    "mj_discrete": ("MJWarp flex, discrete", "mujoco", "s"),
    "mj_euler": ("MJWarp flex, Euler", "mujoco", "o"),
    "mj_trilinear": ("MJWarp flex, trilinear", "mujoco", "^"),
    "gs_fem_explicit": ("Genesis FEM, explicit", "genesis", "o"),
    "gs_fem_implicit": ("Genesis FEM, implicit", "genesis", "s"),
    "gs_ipc": ("Genesis FEM, IPC", "genesis", "D"),
    "gs_mpm": ("Genesis MPM", "genesis", "P"),
    "gs_pbd": ("Genesis PBD", "genesis", "X"),
    "nw_mpm": ("Newton MPM", "newton", "P"),
}
# the steps tried on each mesh (pluck.tasks), and whether they scale with the mesh (then their range is shown)
STEPS = {
    "mj_discrete": ("1, 0.5, 0.25 ms", False),
    "mj_euler": ("0.9, 0.5, 0.25 \N{MULTIPLICATION SIGN} limit", True),
    "mj_trilinear": ("1, 0.5, 0.25 ms", False),
    "gs_fem_explicit": ("0.9, 0.5, 0.25 \N{MULTIPLICATION SIGN} limit", True),
    "gs_fem_implicit": ("1, 0.5, 0.25 ms", False),
    "gs_ipc": ("2, 1, 0.5, 0.25 ms", False),
    "gs_mpm": ("1, 0.5 \N{MULTIPLICATION SIGN} suggested", True),
    "gs_pbd": ("0.9, 0.5, 0.25 \N{MULTIPLICATION SIGN} h_max", True),
    "nw_mpm": ("1, 0.5, 0.25 ms", False),
}
TOP = 100.0   # %, the y axis's top; a run above it diverged
GM = 1e3 * float(np.prod([0.049, 0.047, 0.045]) ** (1 / 3))   # mm, jello_model.SIDES's cube of equal volume


def load(drawn=True):
    rows = [json.loads(p.read_text()) for p in sorted(DATA.glob("*.json"))]
    if not drawn:
        return rows
    return [r for r in rows if not r.get("failed") and not r.get("cut") and np.isfinite(r.get("error", np.nan))]


def steps(name, tried):
    """The legend's line of name's steps: the rule, and if they scale with the mesh, the range tried."""
    rule, scaled = STEPS[name]
    if not scaled:
        return f"h  {rule}"
    h = [1e3 * r["h_s"] for r in tried if r["method"] == name and r.get("h_s")]
    return f"h  {rule}: {max(h):.2g}\N{EN DASH}{min(h):.2g} ms"


def front(points):
    """(x, y, ...) points -> those no cheaper point beats: the best y reached at each x or less."""
    out = []
    for pt in sorted(points):
        if not out or pt[1] < out[-1][1]:
            out.append(pt)
    return out


def size(dx):
    """A marker's area (points^2) for a cell of dx mm: its diameter 4 at 2.35 mm, 13 at 47 mm."""
    return (4 + 9 * np.log(np.asarray(dx) / (GM / 20)) / np.log(20)) ** 2


def main():
    use_house_style()
    rows = load()
    tried = load(drawn=False)
    handles = []

    fig, ax = plt.subplots(figsize=(10.0, 6.0))
    style(ax)
    ax.set_xscale("log")
    ax.set_yscale("log")
    for name, (label, engine, marker) in METHODS.items():
        pts = [(1 / r["speed"], 100 * r["error"], GM / r["cells"]) for r in rows if r["method"] == name]
        if not pts:
            continue
        x, y, dx = np.array(pts).T
        ax.scatter(x, np.minimum(y, TOP), s=size(dx), marker=marker, color=ENGINE[engine], alpha=0.3,
                   edgecolors="none", zorder=2, clip_on=False)
        fx, fy, fdx = np.array(front(pts)).T
        ax.plot(fx, fy, "-", color=ENGINE[engine], lw=2, zorder=3)
        ax.scatter(fx, fy, s=size(fdx), marker=marker, color=ENGINE[engine], edgecolors="white", linewidths=1.0,
                   zorder=4)
        handles.append(Line2D([], [], ls="none", marker=marker, ms=8, color=ENGINE[engine], mec="white",
                              label=f"{label}\n{steps(name, tried)}"))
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
    meshes = sorted({r["cells"] for r in rows})          # the meshes run, each one a size
    ax.add_artist(ax.legend(
        handles=[Line2D([], [], ls="none", marker="o", ms=float(np.sqrt(size(GM / n))), color="#9a9a9a", mec="none",
                        label=f"{n:>2d}   {GM / n:.3g} mm") for n in meshes],
        title="cells per side   \N{GREEK CAPITAL LETTER DELTA}x", title_fontsize=8.5, frameon=False,
        loc="lower left", bbox_to_anchor=(1.01, -0.02), labelspacing=0.55, alignment="left", ncol=2,
        columnspacing=1.2, prop={"family": "monospace", "size": 8.5}))
    # the methods' legend last, the axes' own: the wider one, which tight_layout makes room for
    ax.legend(handles=handles, frameon=False, fontsize=8.5, loc="upper left", bbox_to_anchor=(1.01, 1.02),
              labelspacing=0.7)
    gpu = sorted({r.get("gpu", "?") for r in rows})
    fig.text(0.5, 0.01, f"Jello cube, one {', '.join(gpu)}.  Faint: every run (cells per side, step); on the top edge, the diverged.\n"
             "Line: each method's Pareto front, the smallest error at that wall time or less.  MuJoCo's quadratic flex: not in MJWarp.\n"
             "h: limit, the scheme's stability limit; suggested, Genesis's MPM step 0.02 s/m \N{MULTIPLICATION SIGN} \N{GREEK CAPITAL LETTER DELTA}x; "
             "h_max, PBD's largest step that reaches the GT's sway.",
             ha="center", fontsize=8.5, color=INK2, linespacing=1.4)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    clear_legends(fig)
    for e in ("png", "pdf"):
        fig.savefig(c.RESULTS / f"fig_speed_accuracy.{e}", dpi=200)
    plt.close(fig)
    print("wrote", c.RESULTS / "fig_speed_accuracy.png", len(rows), "points")


if __name__ == "__main__":
    main()

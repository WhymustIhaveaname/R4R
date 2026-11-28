"""The ball press with the sphere's centre at different places over the mesh (run_indent_position.py).

fig_indent_position: one panel per Genesis arm, both cell sizes, against the continuum in the arm's
material as plot_indent.py, F / F_ref - 1 in percent: the force at each named place, at each of
the 32 random ones (faint), their mean (the line) and their standard deviation about it (the band);
below, that standard deviation over the mean.

  python plot_indent_position.py      # also prints the numbers README.zh.md quotes
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import common as c  # noqa: E402
import run_indent_position as rip  # noqa: E402
from figures import INK, INK2, clear_legends, style, use_house_style  # noqa: E402

ARMS = (("gs_fem_explicit", "FEM explicit"), ("gs_fem_implicit", "FEM implicit"), ("gs_ipc", "FEM, IPC coupler"),
        ("gs_mpm", "MPM"), ("gs_pbd", "PBD"))
COLOR = {0.005: "#5598e7", 0.0025: "#1c5cab"}
NAMED = {"vertex": ("o", "a vertex"), "edge": ("s", "an edge's middle"), "face": ("D", "a cell's top face's centre"),
         "triangle": ("^", "a top triangle's centroid")}


def load():
    """{(arm, dx): {name: row}}, the complete groups only."""
    out = {}
    for p in sorted(rip.OUT.glob("*.json")):
        r = json.loads(p.read_text())
        out.setdefault((r["arm"], r["dx"]), {})[r["name"]] = r
    full = len(rip.offsets())
    return {k: g for k, g in out.items() if len(g) == full}


MATERIAL = {"gs_fem_explicit": "neohookean", "gs_fem_implicit": "corotated", "gs_ipc": "neohookean",
            "gs_mpm": "fixed_corotated", "gs_pbd": "neohookean"}


def reference(arm, D):
    """The continuum's force (N) at the depths D, from the caches of DEPTHS and DEEP."""
    import indentation as ind
    import run_indent_particles as rp
    rp.register_fixed_corotated()
    table = dict(zip(np.round(ind.DEPTHS, 6), ind.reference(MATERIAL[arm])))
    table.update(zip(np.round(ind.DEEP, 6), ind.reference(MATERIAL[arm], tuple(ind.DEEP))))
    return np.array([table[d] for d in np.round(D, 6)])


def spread(group):
    """(depths m, mean, standard deviation, the random runs (n, depths))."""
    D = np.array(group["vertex"]["depths"])
    R = np.array([g["force"] for n, g in group.items() if n.startswith("random")])
    return D, R.mean(0), R.std(0, ddof=1), R


def report(data):
    """The numbers: per arm and cell size, at some depths, the spread and each named place."""
    for (arm, dx), g in sorted(data.items()):
        D, m, s, R = spread(g)
        print(f"== {arm} {dx * 1e3:g} mm, h {g['vertex']['h'] * 1e3:.4g} ms")
        for d in (0.25e-3, 0.5e-3, 1e-3, 2.5e-3, 7e-3):
            k = np.flatnonzero(np.isclose(D, d))
            if not len(k):
                continue
            k = k[0]
            named = "  ".join(f"{n} {100 * (g[n]['force'][k] / m[k] - 1):+6.1f}" for n in NAMED)
            ref = reference(arm, D)
            print(f"  {d * 1e3:4g} mm  sd {100 * s[k] / m[k]:5.1f}%  range {100 * (R[:, k].max() - R[:, k].min()) / m[k]:5.1f}%"
                  f"  vs mean: {named}  next vs vertex {100 * (g['vertex_next']['force'][k] / g['vertex']['force'][k] - 1):+.2f}"
                  f"  | vs continuum: mean {100 * (m[k] / ref[k] - 1):+6.1f} vertex {100 * (g['vertex']['force'][k] / ref[k] - 1):+6.1f}")
    check_vertex(data)


def check_vertex(data):
    """The vertex runs against the presses run before (indent_parts, the deep runs): the same press."""
    import plot_indent as pi
    for (arm, dx), g in sorted(data.items()):
        D = np.array(g["vertex"]["depths"])
        F = np.array(g["vertex"]["force"])
        old = {}
        if arm == "gs_ipc":
            rows = [r for r in pi.ipc_rows() if abs(r["dx"] - dx) < 1e-9 and abs(r["h"] - 1e-3) < 1e-9]
        else:
            rows = [json.loads(p.read_text()) for p in (c.RESULTS / "indent_parts").glob(f"{arm}_*.json")]
            rows = [r for r in rows if abs(r["dx"] - dx) < 1e-9 and abs(r["h"] - g["vertex"]["h"]) < 1e-9 and "force" in r]
        for r in rows:
            old.update(zip(np.round(r["depths"], 6), r["force"]))
        if dx == 0.005 and arm in pi.DEEP_RUN:
            r = json.loads((c.RESULTS / pi.DEEP_RUN[arm][0]).read_text())
            old.update(zip(np.round(r["depths"], 6), r["force"]))
        both = [(f, old[d]) for d, f in zip(np.round(D, 6), F) if d in old]
        if both:
            a, b = np.array(both).T
            print(f"  {arm} {dx * 1e3:g} mm vertex against the earlier runs: largest difference "
                  f"{100 * np.abs(a / b - 1).max():.2f}% over {len(both)} depths")


def figure(data):
    use_house_style()
    fig, grid = plt.subplots(2, len(ARMS), figsize=(18, 7.6), sharex=True, gridspec_kw={"height_ratios": (1.6, 1)})
    axes = grid[0]
    for ax, low, (arm, title) in zip(axes, grid[1], ARMS):
        style(ax)
        style(low)
        low.set_yscale("log")
        ax.axhline(0, color="#e4e3df", lw=1, zorder=0)
        for dx, color in COLOR.items():
            g = data.get((arm, dx))
            if g is None:
                continue
            D, m, s, R = spread(g)
            x, ref = D * 1e3, reference(arm, D)
            ax.fill_between(x, 100 * ((m - s) / ref - 1), 100 * ((m + s) / ref - 1), color=color, alpha=0.16, lw=0, zorder=1)
            ax.plot(x, 100 * (m / ref - 1), "-", color=color, lw=1.8, zorder=2)
            for r in R:
                ax.plot(x, 100 * (r / ref - 1), ".", ms=2.5, color=color, alpha=0.35, zorder=2)
            for name, (marker, _) in NAMED.items():
                ax.plot(x, 100 * (np.array(g[name]["force"]) / ref - 1), marker, ms=5, color=color, mec="white",
                        mew=0.5, zorder=3)
            low.plot(x, 100 * s / m, "o-", ms=4, lw=1.5, color=color, mec="white", mew=0.5)
        ax.set_title(f"Genesis 1.5.0, {title}", fontsize=10.5)
        low.set_xlabel(r"depth $\delta$ (mm)")
        low.set_xlim(0, 7.3)
        low.set_ylim(0.1, 100)
        low.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
    axes[0].set_ylabel(r"$F / F_\mathrm{ref} - 1$ (%)")
    grid[1, 0].set_ylabel(r"s.d. / $\bar F$ (%)")
    handles = [plt.Line2D([], [], ls="none", marker=mk, ms=6, color=INK, label=f"centre over {lab}")
               for mk, lab in NAMED.values()]
    handles.append(plt.Line2D([], [], ls="none", marker=".", ms=6, color=INK2, label="centre at random"))
    handles.append(plt.Line2D([], [], color=INK2, lw=1.8, label=r"their mean $\bar F$, band $\pm$ s.d."))
    handles += [plt.Line2D([], [], ls="none", marker="s", ms=8, color=col, label=rf"$\Delta x$ = {dx * 1e3:g} mm")
                for dx, col in COLOR.items()]
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), frameon=False, fontsize=8.5)
    fig.text(0.5, 0.01,
             r"$F$ (N): the force on a 12.7 mm sphere at 2 mm/s into a 10 x 10 x 4 cm slab, $E$ = 11.3 kPa, its centre "
             "offset from the slab's top centre (a vertex; for MPM a grid node) within one cell.\n"
             r"$F_\mathrm{ref}$ (N): the continuum's, in the arm's material (PBD: neo-Hookean).  "
             r"$\bar F$ (N): the mean over 32 centres at random, uniform over the cell, the same for every arm;"
             "\ns.d.: their standard deviation.  5 mm cells to 7 mm, 2.5 mm cells to 2.5 mm; MPM's 2.5 mm cells are "
             r"slower than 0.01x real time.  $h$: FEM explicit half its stability limit, implicit and IPC 1 ms, "
             r"MPM 0.02 $\Delta x$ (s/m), PBD 0.5 $h_{\max}$.",
             ha="center", fontsize=8.5, color=INK2)
    fig.tight_layout(rect=(0, 0.08, 1, 0.94))
    clear_legends(fig)
    for e in ("png", "pdf"):
        fig.savefig(c.RESULTS / f"fig_indent_position.{e}", dpi=200)
    plt.close(fig)
    print("wrote", c.RESULTS / "fig_indent_position.png")


if __name__ == "__main__":
    data = load()
    report(data)
    figure(data)

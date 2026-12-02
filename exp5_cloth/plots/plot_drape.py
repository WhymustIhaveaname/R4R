"""The drape: on each mesh, the mean drape coefficient's error against the reference, renormalized and nominal.

The one figure of experiment 5 that does not draw the optimal parameter.  The drape coefficient moves only as the
cube root of the bending stiffness, so the stiffness read back from it triples every other error, and the rag folds
in more than one way.  So, on each mesh, the mean coefficient over the placements (seeds 1 .. 16) at the pilot
strip's counterterm (renormalized) and at the stiffness given (nominal), against the reference: the finest mesh's
mean at its counterterm.  Theory: zero when renormalized; nominal, (nominal / counterterm)^(1/3) - 1, the strip's
counterterm read through the coefficient's cube root.

fig_drape_gs:          Genesis's FEM cloth (engines/genesis_static.py drape; runs/run_genesis.py compare): kappa* / (D/2)
                       from the strip's linear model on each mesh (genesis_renormalized), nominal kappa = D/2.
fig_drape_mj_discrete, fig_drape_mj_edge:  MuJoCo 4.0.0 (float64), flex discrete, the elastic membrane or edge
                       equalities, masses lumped by area (runs/mj_drape.py compare): D* = D S(dx), S the strip's for
                       those masses, nominal D.

  python plots/plot_drape.py [gs membrane edge]      # results/fig_drape_{gs,mj_discrete,mj_edge}.{png,pdf}
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path[:0] = [str(p) for p in Path(__file__).resolve().parents[1:3]]  # exp5_cloth (its packages), the repository (figures.py)

from theory import common as C  # noqa: E402
from figures import INK, RENORM, clear_legends, style, use_house_style  # noqa: E402

SIZE = (6.4, 6.0)                              # inches, as plot_genesis.py's: the figures share a row in the README
BOTTOM = (0.16 * 2 + 0.06) / SIZE[1]           # room for a caption of two lines
NOMINAL = "#b4b4b4"                            # as experiment 4's nominal runs
SEEDS = range(1, 17)


def genesis_renormalized(n):
    """kappa* / (D/2) of the strip on the mesh of n cells a side: the quadratic in dx fitted to the strip's linear
    model (plot_genesis.strip_theory), as runs/run_genesis.RENORMALIZED names the runs."""
    from plots.plot_genesis import quadratic, strip_theory
    tx, tk = strip_theory()
    c = quadratic(tx, 100 * (tk - 1))[0]
    dx = C.RAG_SIDE / n * 1e3
    return 1 + (c[0] + c[1] * dx + c[2] * dx ** 2) / 100


def runs(engine):
    """{n: {"renormalized" | "nominal": (the stiffness over the nominal, coefficients over the placements)}}."""
    if engine == "gs":
        from runs import run_genesis as RG
        out_dir, name, ks = C.RESULTS / "static_gs", "drape", RG.RENORMALIZED
        for n, k in ks.items():
            assert abs(genesis_renormalized(n) - k) < 1e-4, f"run_genesis.RENORMALIZED[{n}] {k} is not the strip's"
    else:
        from runs import mj_drape as MD
        out_dir, name = C.RESULTS / "drape_mj", engine
        ks = {n: MD.renormalized(n) for n in MD.PLACEMENTS}
    out = {}
    for n, k in ks.items():
        for kind, kk in (("renormalized", k), ("nominal", 1.0)):
            dc = [json.loads(p.read_text())["drape"] for s in SEEDS
                  if (p := out_dir / f"{name}_n{n}_k{kk:g}_s{s}.json").exists()]
            if dc:
                out.setdefault(n, {})[kind] = (kk, np.array(dc))
    return out


def figure(engine):
    title = {"gs": "Genesis FEM cloth, IPC coupler: the drape",
             "membrane": "MuJoCo, flex discrete: the drape, elastic membrane",
             "edge": "MuJoCo, flex discrete: the drape, edge equalities for the stretch"}[engine]
    name = {"gs": "fig_drape_gs", "membrane": "fig_drape_mj_discrete", "edge": "fig_drape_mj_edge"}[engine]
    star, nom = (r"$\kappa^\star$", r"$\kappa = D/2$") if engine == "gs" else (r"$D^\star$", r"$D$")
    data = runs(engine)
    n_ref = max(data)
    k_ref, ref = data[n_ref]["renormalized"]
    ref_mean, ref_se = ref.mean(), ref.std(ddof=1) / np.sqrt(len(ref)) / ref.mean()
    use_house_style()
    fig, ax = plt.subplots(figsize=SIZE)
    style(ax)
    dxs = sorted(C.RAG_SIDE / n * 1e3 for n in data)
    ax.axhline(0, color=INK, lw=1.2, zorder=1, label="theory, renormalized: 0")
    th = [(C.RAG_SIDE / n * 1e3, 100 * ((1 / v["renormalized"][0]) ** (1 / 3) - 1)) for n, v in data.items()
          if "renormalized" in v and "nominal" in v]
    ratio = r"\kappa/\kappa^\star" if engine == "gs" else r"D/D^\star"
    ax.plot(*zip(*th), "o", ms=12, mfc="none", mec=INK, mew=1.2, zorder=2,
            label=f"theory, nominal: $({ratio})^{{1/3}} - 1$")
    print(name, f"reference n {n_ref}: k {k_ref:g}, mean {ref_mean:.4f}, standard error {100 * ref_se:.2f}%, "
          f"{len(ref)} placements")
    for kind, colour, label in (("nominal", NOMINAL, f"nominal {nom}, mean over the placements"),
                                ("renormalized", RENORM, f"renormalized {star}, mean over the placements")):
        pts = [(C.RAG_SIDE / n * 1e3, 100 * (v[kind][1].mean() / ref_mean - 1),
                100 * v[kind][1].std(ddof=1) / np.sqrt(len(v[kind][1])) / ref_mean, len(v[kind][1]))
               for n, v in sorted(data.items()) if kind in v and not (kind == "renormalized" and n == n_ref)]
        if not pts:
            continue
        x, y, e, cnt = (np.array(a) for a in zip(*pts))
        ax.errorbar(x, y, yerr=e, fmt="o", ms=6, color=colour, mec="white", mew=0.6, ecolor=colour, elinewidth=1.2,
                    capsize=3, zorder=4 if kind == "renormalized" else 3, label=label)
        for xi, yi, ei, ci in pts:
            print(f"  {kind:12s} dx {xi:5.3g} mm: error {yi:+6.2f}% +- {ei:.2f}%  ({ci} placements)")
    ax.set_xlim(0, max(dxs) * 1.05)
    ax.set_xlabel(r"$\Delta x$ (mm)", fontsize=9)
    ax.set_ylabel("mean drape coefficient / reference $-$ 1 (%)")
    ax.set_title(title, fontsize=10.5)
    ax.legend(frameon=False, fontsize=8.5, loc="best")
    sym = (r"$\kappa$ (N m): the bending stiffness given to libuipc; $D$ (N m): the cloth's bending rigidity."
           if engine == "gs" else r"$D^\star$, $D$ (N m): the bending rigidity given to MuJoCo, and the cloth's.")
    caption = (sym + "\n" + r"$\Delta x$ (mm): a cell's side.  Reference: the "
               f"{C.RAG_SIDE / n_ref * 1e3:g} mm mesh at {star}, standard error {100 * ref_se:.1f}%.  "
               "Bars: one standard error.")
    fig.text(0.5, 0.008, caption, ha="center", fontsize=8.5, color="#52514e")
    fig.tight_layout(rect=(0, BOTTOM, 1, 1))
    clear_legends(fig)
    for ext in ("png", "pdf"):
        fig.savefig(C.RESULTS / f"{name}.{ext}", dpi=200)
    plt.close(fig)
    print("wrote", C.RESULTS / f"{name}.png")


if __name__ == "__main__":
    for engine in sys.argv[1:] or ["gs", "membrane", "edge"]:
        figure(engine)

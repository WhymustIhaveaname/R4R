"""Genesis 1.5.0's FEM cloth through the IPC coupler: the bending stiffness each mesh needs, kappa*, against dx.

Every figure the same, as experiment 4's: across, the mesh size dx; up, kappa* / (D/2) - 1 in percent, kappa* the
bending stiffness given to libuipc so that the run reads as the reference; rings, the theory on the same mesh; dots,
the runs; dashed, the fit to the dots.

fig_flow_gs:   the pilot's strip.  kappa* fitted to the continuum's first mode at every h (genesis_ipc_strip.py);
               theory, the linear model of the same mesh.
fig_lift_gs:   the lift.  kappa* at which the area under the lifted rag is the heavy elastica's, from a scan of
               kappa on each mesh (engines/genesis_static.py lift, frictionless table); theory, the same lift solved for
               equilibrium on the same mesh (theory/genesis_ipc_statics.py).
fig_flow_gs_beta, fig_lift_gs_beta: the same with kappa by edge, the diagonals half the axis edges' (kappa* the axis
               edges').
The drape's figure, fig_drape_gs, is plots/plot_drape.py's.

  python plots/plot_genesis.py theory            # results/genesis_ipc/theory_dx.json: the strip's theory on dense dx (2 min)
  python plots/plot_genesis.py lift_theory 30 45 60 90 120 180 240    # the lift's theory, results/static_gs/lift_statics_n*.json
  python plots/plot_genesis.py lift_theory_beta 30 45 ...   # with kappa by edge, results/static_gs/lift_statics_beta_n*.json
  python plots/plot_genesis.py [flow lift flow_beta lift_beta]      # results/fig_{flow,lift}_gs[_beta].{png,pdf}
"""

import functools
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path[:0] = [str(p) for p in Path(__file__).resolve().parents[1:3]]  # exp5_cloth (its packages), the repository (figures.py)

from theory import common as C  # noqa: E402
from theory import rag  # noqa: E402
from figures import FIT_COLOR, INK, INK2, RENORM, clear_legends, num, style, use_house_style  # noqa: E402

ENGINE = "Genesis FEM cloth, IPC coupler"
IPC = C.RESULTS / "genesis_ipc"
SIZE = (6.4, 6.0)                              # inches: the three share a row in the README
BOTTOM = (0.16 * 2 + 0.06) / SIZE[1]           # room for a caption of two lines
MESHES = ("grid", "alternating", "unstructured")
# the captions: the symbols and their units
KAPPA = (r"$\kappa^\star$ (N m): the bending stiffness given to libuipc.  $D$ (N m): the cloth's bending rigidity." + "\n"
         r"$\Delta x$ (mm): a cell's side.")
KAPPA_BETA = (r"$\kappa^\star$ (N m): libuipc's $\kappa$ on the axis edges (half on the diagonals).  $D$ (N m): the cloth's "
              "bending rigidity.\n" + r"$\Delta x$ (mm): a cell's side.")


def quadratic(x, y):
    """Least-squares c_0 + c_1 x + c_2 x^2: (c_0, c_1, c_2), R^2."""
    c = np.polyfit(x, y, 2)[::-1]
    fit = c[0] + c[1] * x + c[2] * x ** 2
    return c, 1 - np.sum((y - fit) ** 2) / np.sum((y - np.mean(y)) ** 2)


def strip_theory(edges="uniform"):
    """dx (mm) and kappa* / (D/2) = 1 / S_D of the strip's linear model on the alternating mesh, dense in dx; edges
    "beta": kappa by edge, the axis edges' kappa* (the diagonals half)."""
    th = np.array(json.loads((IPC / "theory_dx.json").read_text())["alternating" + ("" if edges == "uniform" else "_" + edges)])
    return th[:, 0] * 1e3, 1 / th[:, 1]


def figure(name, rows, what, theory_label, dots_label, caption, theory_c=None):
    """rows: [(dx in mm, kappa* / (D/2) from the runs, the theory's)].  theory_c: (c_0, c_1) of the theory, in the
    plot's units, if it comes from more points than the rings."""
    dx, k_run, k_th = (np.array(v, float) for v in zip(*sorted(rows)))
    y_run, y_th = 100 * (k_run - 1), 100 * (k_th - 1)
    use_house_style()
    fig, ax = plt.subplots(figsize=SIZE)
    style(ax)
    if theory_c is None:
        theory_c = quadratic(dx, y_th)[0]
    ax.plot(dx, y_th, "o", ms=12, mfc="none", mec=INK, mew=1.2, zorder=2,
            label=f"theory, {theory_label}:\n$c_0$ = {num(theory_c[0])}, $c_1$ = {num(theory_c[1])}")
    c, r2 = quadratic(dx, y_run)
    xd = np.linspace(0, dx.max() * 1.05, 200)
    ax.plot(xd, c[0] + c[1] * xd + c[2] * xd ** 2, color=FIT_COLOR, lw=2, ls="--", zorder=1,
            label=f"fit: $c_0 + c_1 \\Delta x + c_2 \\Delta x^2$, $R^2$ = {r2:.4f}\n"
                  f"$c_0$ = {num(c[0])}, $c_1$ = {num(c[1])}, $c_2$ = {num(c[2])}")
    ax.plot(dx, y_run, "o", ms=5, color=RENORM, mec="white", mew=0.6, zorder=4, label=dots_label)
    ax.set_xlim(0, dx.max() * 1.05)
    ax.set_xlabel(r"$\Delta x$ (mm)", fontsize=9)
    ax.set_ylabel(r"$\kappa^\star / (D/2) - 1$ (%)")
    ax.set_title(f"{ENGINE}: {what}", fontsize=10.5)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    fig.text(0.5, 0.008, caption, ha="center", fontsize=8.5, color=INK2)
    fig.tight_layout(rect=(0, BOTTOM, 1, 1))
    clear_legends(fig)
    for ext in ("png", "pdf"):
        fig.savefig(C.RESULTS / f"{name}.{ext}", dpi=200)
    plt.close(fig)
    print("wrote", C.RESULTS / f"{name}.png")
    for d, a, b in zip(dx, k_run, k_th):
        print(f"  dx {d:.3g} mm  kappa*/(D/2): runs {a:.4f}  theory {b:.4f}  ({100 * (a / b - 1):+.2f}%)")


# ---- the pilot's strip --------------------------------------------------------------------------------

def theory():
    """S_D of the strip from the linear model of each mesh on dense dx (square cells: n a multiple of 5, 2n/5 across
    the 4 cm width), into results/genesis_ipc/theory_dx.json (its other keys kept); "alternating_beta", the alternating
    mesh with kappa by edge (the diagonals half the axis edges')."""
    from runs import genesis_ipc_strip as GSt
    from engines import strip
    w0 = strip.omega_continuum(0)
    path = IPC / "theory_dx.json"
    out = json.loads(path.read_text()) if path.exists() else {}         # other keys kept
    out |= {kind: [(strip.L / n, (GSt.predicted(kind, n, 1e-3)["omega_s"] / w0) ** 2) for n in range(5, 81, 5)]
            for kind in MESHES}
    out["alternating_beta"] = [(strip.L / n, (GSt.predicted("alternating", n, 1e-3, edges="beta")["omega_s"] / w0) ** 2)
                               for n in range(5, 81, 5)]
    path.write_text(json.dumps(out))


def flow(edges="uniform"):
    from engines import strip
    w0 = strip.omega_continuum(0)
    mine = [v for v in json.loads((IPC / ("strip_alternating.json" if edges == "uniform" else
                                          f"strip_alternating_{edges}.json")).read_text()).values()
            if not v.get("skipped")]
    hs = sorted({r["h"] for r in mine})
    from runs import genesis_ipc_strip as GSt
    # the rings: the linear model of today (its Hessian exact since 2026-12-06; the runs' own records keep the
    # central-difference model they were fitted next to, up to 1.6e-5 apart)
    S_D = {n: (GSt.predicted("alternating", n, 1e-3, edges=edges)["omega_s"] / w0) ** 2 for n in {r["n"] for r in mine}}
    rows = [(dx * 1e3, np.mean([r["D_star"] for r in mine if r["dx"] == dx]),          # the average over h
             np.mean([r["T"] / S_D[r["n"]] for r in mine if r["dx"] == dx]))
            for dx in sorted({r["dx"] for r in mine})]
    tx, tk = strip_theory(edges)
    caption = (KAPPA if edges == "uniform" else KAPPA_BETA) + "  " + r"$h$ (ms): the time step.  $c_i$ (% / mm$^i$): the coefficients."
    figure("fig_flow_gs" + ("" if edges == "uniform" else f"_{edges}"), rows,
           "the pilot's strip" + ("" if edges == "uniform" else r", $\kappa$ by edge"), "the linear model of the same mesh",
           f"runs, average over $h$ = {hs[0] * 1e3:g} to {hs[-1] * 1e3:g} ms", caption,
           theory_c=quadratic(tx, 100 * (tk - 1))[0])


# ---- the lift -----------------------------------------------------------------------------------------

def lift_fits(edges="uniform"):
    """n -> (kappa* / (D/2) at which the runs' area under the lifted rag is the heavy elastica's, the jaws' height
    over the settled rag), from the scan of kappa on each mesh."""
    from engines import genesis_static as GT
    elastica = functools.lru_cache(None)(lambda z_um: rag.elastica(Z=z_um * 1e-6)[1])
    scans = {}                                            # n -> [(kappa / (D/2), A / A_elastica, Z)]
    for p in sorted(GT.OUT.glob("lift_n*_k*_mu0" + ("" if edges == "uniform" else f"_{edges}") + ".json")):
        r = json.loads(p.read_text())
        scans.setdefault(r["n"], []).append((r["k"], r["lifted"] / elastica(round(r["Z"] * 1e6)), r["Z"]))
    out = {}
    for n, scan in sorted(scans.items()):
        k, a, Z = np.array(sorted(scan)).T
        if a.min() <= 1 <= a.max():
            out[n] = (float(np.exp(np.interp(0.0, np.log(a), np.log(k)))), float(Z.mean()))
        else:
            print(f"lift n {n}: the scan does not reach the elastica's area ({a.min():.3f} to {a.max():.3f})")
    return out


def lift_theory(*ns, edges="uniform"):
    """The same lift solved for equilibrium on each mesh itself (theory/genesis_ipc_statics.py): kappa* / (D/2) into
    results/static_gs/lift_statics_n{n}.json (lift_statics_beta_n{n}.json with kappa by edge).  Minutes on the fine
    meshes."""
    from engines import genesis_static as GT
    from theory import genesis_ipc_statics as GS
    fits = lift_fits(edges)
    for n in map(int, ns):
        k_fit, Z = fits[n]
        k = GS.kappa_statics(n, Z, k0=k_fit, edges=edges)
        (GT.OUT / statics_name(n, edges)).write_text(json.dumps(dict(n=n, Z=Z, kappa=k, edges=edges)))
        print(f"lift theory n {n} edges {edges}: {k:.4f} (runs {k_fit:.4f})", flush=True)


def statics_name(n, edges="uniform"):
    return f"lift_statics_n{n}.json" if edges == "uniform" else f"lift_statics_{edges}_n{n}.json"


def lift(edges="uniform"):
    from engines import genesis_static as GT
    rows = []
    for n, (k_fit, _) in lift_fits(edges).items():
        p = GT.OUT / statics_name(n, edges)
        if p.exists():
            rows.append((C.RAG_SIDE / n * 1e3, k_fit, json.loads(p.read_text())["kappa"]))
        else:
            print(f"lift n {n}: no theory yet (python plots/plot_genesis.py lift_theory{'' if edges == 'uniform' else '_' + edges} {n})")
    caption = (KAPPA if edges == "uniform" else KAPPA_BETA) + "  " + r"$c_i$ (% / mm$^i$): the coefficients."
    figure("fig_lift_gs" + ("" if edges == "uniform" else f"_{edges}"), rows,
           "the lift" + ("" if edges == "uniform" else r", $\kappa$ by edge"), "the same mesh in equilibrium",
           "runs, one fit per mesh", caption)


if __name__ == "__main__":
    if sys.argv[1:2] == ["lift_theory"]:
        lift_theory(*sys.argv[2:])
    elif sys.argv[1:2] == ["lift_theory_beta"]:
        lift_theory(*sys.argv[2:], edges="beta")
    else:
        targets = {"flow": flow, "lift": lift, "theory": theory, "flow_beta": lambda: flow("beta"),
                   "lift_beta": lambda: lift("beta")}
        for w in sys.argv[1:] or ["flow", "lift", "flow_beta", "lift_beta"]:
            targets[w]()

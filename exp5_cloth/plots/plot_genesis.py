"""Genesis 1.5.0's FEM cloth through the IPC coupler: the bending stiffness each mesh needs, kappa*, against dx.

Every figure the same, as experiment 4's: across, the mesh size dx; up, kappa* / (D/2) - 1 in percent, kappa* the
bending stiffness given to libuipc so that the run reads as the reference; rings, the theory on the same mesh; dots,
the runs; dashed, the fit to the dots.

fig_flow_gs:   the pilot's strip.  kappa* fitted to the continuum's first mode at every h (genesis_ipc_strip.py);
               theory, the linear model of the same mesh.
fig_lift_gs:   the lift.  kappa* at which the area under the lifted rag is the heavy elastica's, from a scan of
               kappa on each mesh (engines/genesis_static.py lift, frictionless table); theory, the same lift solved for
               equilibrium on the same mesh (theory/genesis_ipc_statics.py).
fig_drape_gs:  the drape.  kappa* at which the mean drape coefficient over the placements is the 5 mm mesh's at the
               strip's kappa*, from three kappa on each mesh, sixteen placements each (engines/genesis_static.py drape);
               theory, the strip's; a bar of one standard error on each dot, and no fit: the dots follow no law.
               drape_table prints the means, their spread and their slope in kappa.

  python plots/plot_genesis.py theory            # results/genesis_ipc/theory_dx.json: the strip's theory on dense dx (2 min)
  python plots/plot_genesis.py lift_theory 30 45 60 90 120 180 240    # the lift's theory, results/static_gs/lift_statics_n*.json
  python plots/plot_genesis.py [flow lift drape drape_table]  # results/fig_{flow,lift,drape}_gs.{png,pdf}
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

ENGINE = "Genesis 1.5.0, FEM cloth through the IPC coupler (libuipc 0.0.30)"
IPC = C.RESULTS / "genesis_ipc"
SIZE = (6.4, 6.0)                              # inches: the three share a row in the README
BOTTOM = (0.16 * 6 + 0.06) / SIZE[1]           # room for a caption of six lines
MESHES = ("grid", "alternating", "unstructured")


def quadratic(x, y):
    """Least-squares c_0 + c_1 x + c_2 x^2: (c_0, c_1, c_2), R^2."""
    c = np.polyfit(x, y, 2)[::-1]
    fit = c[0] + c[1] * x + c[2] * x ** 2
    return c, 1 - np.sum((y - fit) ** 2) / np.sum((y - np.mean(y)) ** 2)


def strip_theory():
    """dx (mm) and kappa* / (D/2) = 1 / S_D of the strip's linear model on the alternating mesh, dense in dx."""
    th = np.array(json.loads((IPC / "theory_dx.json").read_text())["alternating"])
    return th[:, 0] * 1e3, 1 / th[:, 1]


def figure(name, rows, what, theory_label, dots_label, caption, theory_c=None, fit=True):
    """rows: [(dx in mm, kappa* / (D/2) from the runs, the theory's)], or with a fourth entry, the runs' standard
    error, drawn as a bar.  theory_c: (c_0, c_1) of the theory, in the plot's units, if it comes from more points
    than the rings.  fit: draw the fit to the runs; without it (the runs follow no law) the title states their
    largest departure from the theory instead of their agreement."""
    rows = sorted(rows)
    err = 100 * np.array([r[3] for r in rows]) if len(rows[0]) > 3 else None
    dx, k_run, k_th = (np.array(v, float) for v in zip(*(r[:3] for r in rows)))
    y_run, y_th = 100 * (k_run - 1), 100 * (k_th - 1)
    use_house_style()
    fig, ax = plt.subplots(figsize=SIZE)
    style(ax)
    if theory_c is None:
        theory_c = quadratic(dx, y_th)[0]
    ax.plot(dx, y_th, "o", ms=12, mfc="none", mec=INK, mew=1.2, zorder=2,
            label=f"theory, {theory_label}:\n$c_0$ = {num(theory_c[0])}, $c_1$ = {num(theory_c[1])}")
    if fit:
        c, r2 = quadratic(dx, y_run)
        xd = np.linspace(0, dx.max() * 1.05, 200)
        ax.plot(xd, c[0] + c[1] * xd + c[2] * xd ** 2, color=FIT_COLOR, lw=2, ls="--", zorder=1,
                label=f"fit: $c_0 + c_1 \\Delta x + c_2 \\Delta x^2$, $R^2$ = {r2:.4f}\n"
                      f"$c_0$ = {num(c[0])}, $c_1$ = {num(c[1])}, $c_2$ = {num(c[2])}")
    if err is not None:
        ax.errorbar(dx, y_run, yerr=err, fmt="none", ecolor=RENORM, elinewidth=1.2, capsize=2.5, zorder=3)
    ax.plot(dx, y_run, "o", ms=5, color=RENORM, mec="white", mew=0.6, zorder=4, label=dots_label)
    worst = 100 * np.abs(k_run / k_th - 1).max()
    ax.set_xlim(0, dx.max() * 1.05)
    ax.set_xlabel(r"$\Delta x$ (mm)", fontsize=9)
    ax.set_ylabel(r"$\kappa^\star / (D/2) - 1$ (%)")
    within = f"{worst:.0f}%" if worst >= 10 else f"{worst:.2g}%" if worst >= 0.01 else f"{worst:.0e}%"
    verdict = f"runs within {within} of the theory" if fit else f"runs up to {within} off the theory"
    ax.set_title(f"{ENGINE}:\n{what}, {verdict}", fontsize=10.5)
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
    the 4 cm width), into results/genesis_ipc/theory_dx.json."""
    from runs import genesis_ipc_strip as GSt
    from engines import strip
    w0 = strip.omega_continuum(0)
    out = {kind: [(strip.L / n, (GSt.predicted(kind, n, 1e-3)["omega_s"] / w0) ** 2) for n in range(5, 81, 5)]
           for kind in MESHES}
    (IPC / "theory_dx.json").write_text(json.dumps(out))


def flow():
    from engines import strip
    runs = {k: [v for v in json.loads((IPC / f"strip_{k}.json").read_text()).values() if not v.get("skipped")]
            for k in MESHES}
    w0 = strip.omega_continuum(0)
    mine = runs["alternating"]
    hs = sorted({r["h"] for r in mine})
    rows = [(dx * 1e3, np.mean([r["D_star"] for r in mine if r["dx"] == dx]),          # the average over h
             np.mean([r["T"] / (r["linear_mode1"]["omega_s"] / w0) ** 2 for r in mine if r["dx"] == dx]))
            for dx in sorted({r["dx"] for r in mine})]
    tx, tk = strip_theory()
    others = "; ".join(f"{kind}, {len(rs)} runs within {100 * max(abs(r['D_star'] / r['D_star_pred'] - 1) for r in rs):.2g}%"
                       for kind, rs in runs.items() if kind != "alternating")
    caption = (r"$\kappa^\star$ (N m): the bending stiffness given to libuipc so that a clamped "
               f"{strip.L * 100:g} x {strip.W * 100:g} cm strip's first mode\n"
               f"has the continuum's frequency, {w0 / 2 / np.pi:.2f} Hz at $D$ = 5 $\\mu$N m.  Genesis gives $\\kappa = D/2$.\n"
               r"Theory: $\kappa^\star = (D/2)\,T(h)/S_D(\Delta x)$, $S_D$ from the linear model of the same mesh (libuipc's"
               "\nhinge energy, area-lumped masses), an eigenproblem; $T - 1 < 7\\times10^{-4}$ up to 20 ms.\n"
               f"Mesh: alternating diagonals.  The other meshes against their own linear model:\n{others}.")
    figure("fig_flow_gs", rows, "the pilot's strip", "the linear model of the same mesh",
           f"runs, average over $h$ = {hs[0] * 1e3:g} to {hs[-1] * 1e3:g} ms", caption,
           theory_c=quadratic(tx, 100 * (tk - 1))[0])


# ---- the lift -----------------------------------------------------------------------------------------

def lift_fits():
    """n -> (kappa* / (D/2) at which the runs' area under the lifted rag is the heavy elastica's, the jaws' height
    over the settled rag), from the scan of kappa on each mesh."""
    from engines import genesis_static as GT
    elastica = functools.lru_cache(None)(lambda z_um: rag.elastica(Z=z_um * 1e-6)[1])
    scans = {}                                            # n -> [(kappa / (D/2), A / A_elastica, Z)]
    for p in sorted(GT.OUT.glob("lift_n*_k*_mu0.json")):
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


def lift_theory(*ns):
    """The same lift solved for equilibrium on each mesh itself (theory/genesis_ipc_statics.py): kappa* / (D/2) into
    results/static_gs/lift_statics_n{n}.json.  Minutes on the fine meshes."""
    from engines import genesis_static as GT
    from theory import genesis_ipc_statics as GS
    fits = lift_fits()
    for n in map(int, ns):
        k_fit, Z = fits[n]
        k = GS.kappa_statics(n, Z, k0=k_fit)
        (GT.OUT / f"lift_statics_n{n}.json").write_text(json.dumps(dict(n=n, Z=Z, kappa=k)))
        print(f"lift theory n {n}: {k:.4f} (runs {k_fit:.4f})", flush=True)


def lift():
    from engines import genesis_static as GT
    rows = []
    for n, (k_fit, _) in lift_fits().items():
        p = GT.OUT / f"lift_statics_n{n}.json"
        if p.exists():
            rows.append((C.RAG_SIDE / n * 1e3, k_fit, json.loads(p.read_text())["kappa"]))
        else:
            print(f"lift n {n}: no theory yet (python plots/plot_genesis.py lift_theory {n})")
    caption = (f"$\\kappa^\\star$ (N m): the bending stiffness given to libuipc so that the area under the lifted rag is the\n"
               f"heavy elastica's for $D$ = 5 $\\mu$N m, the jaws holding its edge {rag.Z_LIFT * 100:g} cm up; 30 x 30 cm, "
               r"$\rho_A$ = 0.2 kg/m$^2$," + "\nat rest on a frictionless table.  Runs: a scan of $\\kappa$ on each mesh, "
               "equilibria by backward Euler at $h$ = 50 ms.\n"
               "Theory: the same lift solved for equilibrium on the same mesh, with libuipc's hinge and membrane\n"
               "energies and area-lumped masses, on a rigid table.  Mesh: alternating diagonals.")
    figure("fig_lift_gs", rows, "the lift", "the same mesh in equilibrium", "runs, one fit per mesh", caption)


# ---- the drape ----------------------------------------------------------------------------------------

DRAPE_REF = 60            # cells a side of the reference mesh, 5 mm


def drape_levels():
    """n -> (the mean over its runs of ln(coefficient) - ln(kappa / (D/2)) / 3, its standard error, the runs):
    the drape coefficient goes as kappa^(1/3) (the overhang bends within a bending length (D / rho_A g)^(1/3) of
    the disc's edge), and one run is one placement, so a mesh's reading is its mean over the placements.  Only the
    placements run at every kappa count, so that the mean is balanced."""
    from engines import genesis_static as GT
    from runs import run_genesis as RG
    runs = {}
    for p in sorted(GT.OUT.glob("drape_n*_k*_s*.json")):
        r = json.loads(p.read_text())
        runs.setdefault(r["n"], []).append(r)
    out = {}
    for n, rs in sorted(runs.items()):
        whole = {seed for seed in {r["seed"] for r in rs} if {r["k"] for r in rs if r["seed"] == seed} >= set(RG.DRAPE_KS)}
        rs = [r for r in rs if r["seed"] in whole]
        v = np.log([r["drape"] for r in rs]) - np.log([r["k"] for r in rs]) / 3
        out[n] = (float(v.mean()), float(v.std(ddof=1) / np.sqrt(len(v))), rs)
    return out


def drape_table():
    """Per mesh and kappa: the mean coefficient over the placements, one run's standard deviation, the folds; and
    the slope of ln(mean) against ln(kappa)."""
    for n, (_, _, rs) in drape_levels().items():
        ks = sorted({r["k"] for r in rs})
        means = []
        for k in ks:
            d = np.array([r["drape"] for r in rs if r["k"] == k])
            f = sorted(r["folds"] for r in rs if r["k"] == k)
            means.append(d.mean())
            print(f"n {n} k {k:g}: mean {d.mean():.4f} sd {d.std(ddof=1):.4f} ({100 * d.std(ddof=1) / d.mean():.1f}%) "
                  f"se {d.std(ddof=1) / np.sqrt(len(d)):.4f}  {len(d)} placements, folds {f[0]} to {f[-1]}")
        if len(ks) > 1:
            print(f"n {n}: slope of ln(mean) against ln(kappa) {np.polyfit(np.log(ks), np.log(means), 1)[0]:.3f} (theory 1/3)")


def drape():
    lv = drape_levels()
    tx, tk = strip_theory()
    c_th = quadratic(tx, 100 * (tk - 1))[0]
    theory = lambda dx: 1 + (c_th[0] + c_th[1] * dx + c_th[2] * dx ** 2) / 100        # noqa: E731
    dx_ref = C.RAG_SIDE / DRAPE_REF * 1e3
    k_ref = theory(dx_ref)
    rows = []
    for n, (level, se, _) in lv.items():
        if n != DRAPE_REF:
            k_star = k_ref * float(np.exp(3 * (lv[DRAPE_REF][0] - level)))
            rows.append((C.RAG_SIDE / n * 1e3, k_star, theory(C.RAG_SIDE / n * 1e3), 3 * se * k_star))
    counts = sorted({len(v[2]) // 3 for v in lv.values()})
    dc_ref = float(np.exp(lv[DRAPE_REF][0]) * k_ref ** (1 / 3))
    caption = (r"$\kappa^\star$ (N m): the bending stiffness given to libuipc so that the rag's mean drape coefficient is the" + "\n"
               f"{dx_ref:g} mm mesh's at the strip's $\\kappa^\\star$, {dc_ref:.3f} (its standard error {100 * lv[DRAPE_REF][1]:.1f}%: "
               f"every dot moves together by {300 * lv[DRAPE_REF][1]:.1f}% of $\\kappa^\\star$).\n"
               f"30 x 30 cm rag dropped on a {2 * rag.DISC_R * 100:g} cm disc (Garcia-Camacho et al.), frictionless, its centre held;\n"
               r"$\rho_A$ = 0.2 kg/m$^2$, $D$ = 5 $\mu$N m.  The rag folds in more than one way: a run is one placement" + "\n"
               f"(start heights random in 0 to 0.1 mm); a mesh's reading is its mean over {counts[0]} to {counts[-1]} placements at\n"
               r"$\kappa$ = 0.3, 0.45, 0.65 $(D/2)$ each, coefficient $\propto \kappa^{1/3}$.  Bars: one standard error.  "
               "Theory: the pilot's strip.")
    figure("fig_drape_gs", rows, "the drape", "the pilot's strip", "runs, the mean over the placements", caption,
           theory_c=c_th, fit=False)


if __name__ == "__main__":
    if sys.argv[1:2] == ["lift_theory"]:
        lift_theory(*sys.argv[2:])
    else:
        for w in sys.argv[1:] or ["flow", "lift", "drape"]:
            globals()[w]()

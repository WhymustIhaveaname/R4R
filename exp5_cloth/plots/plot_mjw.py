"""MuJoCo's flex with `discrete`, in MJWarp: the parameter each mesh or step needs, against dx or h.

Every figure as experiment 4's: across, the discretization; up, the parameter at which the run reads as the
reference; black, the theory (a line where it is a function of h, rings where it exists per mesh); dots, the
runs; dashed, the fit to the dots.

fig_flow_mjw_discrete:  the strip (mjw_strip.py).  zeta* against h, with backward Euler's theory; D* against dx,
                        with S(dx) from the mesh's own modes.  D*'s own h theory, T(h), is flat (T - 1 < 0.3 % up
                        to 20 ms), so it has no panel.
fig_flow_mjw_solref:    the hanging sheet with edge equalities (mjw_hang.py tau).  tau*, the solref time constant
                        at which the sheet stretches 1 % under its weight; theory, the statics of the same mesh.
fig_flow_mjw_inertiabox: the same sheet in air (mjw_hang.py box).  inertiabox*, at which air adds 0.01 to the
                        swing's damping ratio; theory, MuJoCo's inertia-box fluid model on the same mesh.

fig_flow_mjw_edge:      the strip with edge equalities for the stretch (mjw_strip.py --arm bend), as the first.
fig_flow_mjw_euler:     the strip under the integrator Euler (mjw_strip.py --arm euler), without damping: D* against
                        dx only, since symplectic Euler's own factor is flat (1 - (w h)^2 / 12) and it has no
                        damping.  Dots, MuJoCo (float64); hollow, MJWarp (float32).
fig_flow_mjw_trilinear: the strip as a lattice, dof="trilinear" (mjw_strip.py --arm lattice --engine mj: MJWarp's
                        float32 does not run it).  D* against h, with the theory of the mixed step (the faces implicit,
                        the bending explicit), below each mesh's limit; D* against dx, with the lattice's own modes.
fig_lift_mjw_discrete, fig_lift_mjw_edge, fig_lift_mjw_euler:  the lift (mjw_lift.py), with the elastic membrane,
                        with edge equalities, and with the membrane under Euler.  D* at which the area under the
                        lifted rag is the heavy elastica's, from a scan of the rigidity on each mesh; theory, the
                        same lift in equilibrium on the same mesh (Euler's: the membrane's, the same model at rest).

The drape's figures, fig_drape_mj_discrete, fig_drape_mj_edge and fig_drape_mj_euler, are plots/plot_drape.py's.

  python plots/plot_mjw.py [strip edge euler trilinear hang lift]     # every figure from the stored files
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path[:0] = [str(p) for p in Path(__file__).resolve().parents[1:3]]  # exp5_cloth (its packages), the repository (figures.py)

from theory import common as C  # noqa: E402
from engines import strip  # noqa: E402
from figures import FIT_COLOR, INK, INK2, RENORM, clear_legends, num, style, use_house_style  # noqa: E402

KIND = "alternating"
DX_COLOR = {20.0: "#86b6ef", 10.0: "#5598e7", 5.0: "#2a78d6", 2.5: "#104281"}
DX_SIZE = {20.0: 11.0, 10.0: 9.0, 5.0: 7.0, 2.5: 5.0}   # rings where they coincide
MISFIT_MAX = 1e-4      # float32: the fit stops near 1e-6
AT_REST = 1e-3         # m/s: a lift is read only if no vertex moves faster at its end (the runs at rest: 2e-5)
ENGINE = "MJWarp, flex discrete"
SIZE = (6.4, 6.0)                              # inches, as plot_genesis.py's
BOTTOM = (0.16 * 2 + 0.06) / SIZE[1]           # room for a caption of two lines
# the captions: the symbols and their units
D_STAR = (r"$D^\star$ (N m): the bending rigidity given to MuJoCo.  $D$ (N m): the cloth's." + "\n"
          r"$\Delta x$ (mm): a cell's side.")


def f_axis(ax):
    top = ax.secondary_xaxis("top")
    ticks = [(1000, "1k"), (500, "500"), (200, "200"), (100, "100")]
    top.set_xticks([1e3 / f for f, _ in ticks])
    top.set_xticklabels([t for _, t in ticks], fontsize=8, color=INK2)
    top.set_xlabel("$f$ (Hz)", fontsize=8, color=INK2, labelpad=2)


def points(ax, rows, x, y):
    for k, color in sorted(DX_COLOR.items(), key=lambda kc: -DX_SIZE[kc[0]]):
        sel = [r for r in rows if round(r["dx"] * 1e3, 1) == k]
        if sel:
            ax.plot([x(r) for r in sel], [y(r) for r in sel], "o", ms=DX_SIZE[k], color=color, mec="white",
                    mew=0.7, zorder=3)


def quadratic(x, y):
    """Least-squares c_0 + c_1 x + c_2 x^2: (c_0, c_1, c_2), R^2."""
    c = np.polyfit(x, y, 2)[::-1]
    fit = c[0] + c[1] * x + c[2] * x ** 2
    return c, 1 - np.sum((y - fit) ** 2) / np.sum((y - np.mean(y)) ** 2)


def figure(name, rows, what, theory_label, dots_label, caption, ylabel, percent=False, other=(), other_label=None,
           engine=None):
    """plot_genesis.py's figure.  rows: [(dx in mm, the parameter from the runs, the theory's)], drawn in its own
    units, or with percent as 100 (value - 1), a ratio to the true parameter.  other: rows from another engine,
    drawn as hollow dots under other_label; the fit takes both kinds.  engine: the title's, if not MJWarp's."""
    val = lambda v: 100 * (np.asarray(v, float) - 1) if percent else np.asarray(v, float)      # noqa: E731
    dx, v_run, v_th = (np.array(v, float) for v in zip(*sorted(rows)))
    ox, o_run, o_th = (np.array(v, float) for v in zip(*sorted(other))) if other else (np.zeros(0),) * 3
    ax_, a_run, a_th = np.concatenate([dx, ox]), np.concatenate([v_run, o_run]), np.concatenate([v_th, o_th])
    use_house_style()
    fig, ax = plt.subplots(figsize=SIZE)
    style(ax)
    theory_c = quadratic(ax_, val(a_th))[0]
    ax.plot(ax_, val(a_th), "o", ms=12, mfc="none", mec=INK, mew=1.2, zorder=2,
            label=f"theory, {theory_label}:\n$c_0$ = {num(theory_c[0])}, $c_1$ = {num(theory_c[1])}")
    c, r2 = quadratic(ax_, val(a_run))
    xd = np.linspace(0, ax_.max() * 1.05, 200)
    ax.plot(xd, c[0] + c[1] * xd + c[2] * xd ** 2, color=FIT_COLOR, lw=2, ls="--", zorder=1,
            label=f"fit: $c_0 + c_1 \\Delta x + c_2 \\Delta x^2$, $R^2$ = {r2:.4f}\n"
                  f"$c_0$ = {num(c[0])}, $c_1$ = {num(c[1])}, $c_2$ = {num(c[2])}")
    ax.plot(dx, val(v_run), "o", ms=5, color=RENORM, mec="white", mew=0.6, zorder=4, label=dots_label)
    if len(ox):
        ax.plot(ox, val(o_run), "o", ms=5, mfc="white", mec=RENORM, mew=1.2, zorder=3, label=other_label)
    ax.set_xlim(0, ax_.max() * 1.05)
    ax.set_xlabel(r"$\Delta x$ (mm)", fontsize=9)
    ax.set_ylabel(ylabel)
    ax.set_title(f"{engine or ENGINE}: {what}", fontsize=10.5)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    fig.text(0.5, 0.008, caption, ha="center", fontsize=8.5, color=INK2)
    fig.tight_layout(rect=(0, BOTTOM, 1, 1))
    clear_legends(fig)
    for ext in ("png", "pdf"):
        fig.savefig(C.RESULTS / f"{name}.{ext}", dpi=200)
    plt.close(fig)
    print("wrote", C.RESULTS / f"{name}.png")
    for d, a_, b_ in zip(dx, v_run, v_th):
        print(f"  dx {d:.3g} mm  runs {a_:.5g}  theory {b_:.5g}  ({100 * (a_ / b_ - 1):+.3f}%)")
    for d, a_, b_ in zip(ox, o_run, o_th):
        print(f"  dx {d:.3g} mm  {other_label.split(',')[0]} {a_:.5g}  theory {b_:.5g}  ({100 * (a_ / b_ - 1):+.3f}%)")


def strip_T(h):
    from theory import strip_theory
    return strip_theory.T(h)[0]


def strip_figure(arm="both"):
    """arm "both": the elastic membrane, fig_flow_mjw_discrete; "bend": edge equalities, fig_flow_mjw_edge."""
    use_house_style()
    files, name = ("discrete", "fig_flow_mjw_discrete") if arm == "both" else ("edge", "fig_flow_mjw_edge")
    rows = [json.loads(p.read_text()) for p in sorted((C.RESULTS / "flow_mjw").glob(f"strip_{KIND}_{files}_*.json"))]
    out = [r for r in rows if not r["misfit"] < MISFIT_MAX]
    for r in out:
        print(f"left out: dx {r['dx'] * 1e3:g} mm, h {r['h'] * 1e3:g} ms, misfit {r['misfit']:.1e}")
    rows = [r for r in rows if r["misfit"] < MISFIT_MAX]
    S = json.loads((C.RESULTS / "flow_mj" / "strip_S.json").read_text())
    w0, z0 = strip.omega_continuum(), C.ZETA0
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.6))
    for ax in axes:
        style(ax)

    # the damping against h: zeta* = zeta - w h / 2 + zeta (w h)^2 / 12
    ax = axes[0]
    hs = np.linspace(0, 10.4, 200)
    t1, t2 = -100 * w0 / (2 * z0) * 1e-3, 100 * w0**2 / 12 * 1e-6          # % per ms, per ms^2
    ax.axhline(0, color="#e4e3df", lw=1, zorder=0)
    ax.plot(hs, t1 * hs + t2 * hs**2, color=INK, lw=1.4, zorder=1, label=f"theory: $c_1$ = {num(t1)}")
    h = np.array([r["h"] * 1e3 for r in rows])
    y = np.array([100 * (r["zeta_star"] / z0 - 1) for r in rows])
    A = np.stack([h, h**2], 1)
    c = np.linalg.lstsq(A, y, rcond=None)[0]
    r2 = 1 - np.sum((y - A @ c) ** 2) / np.sum((y - y.mean()) ** 2)
    ax.plot(hs, c[0] * hs + c[1] * hs**2, color=FIT_COLOR, lw=2, ls="--", zorder=2,
            label=f"fit: $c_1 h + c_2 h^2$, $R^2$ = {r2:.4f}\n$c_1$ = {num(c[0])}, $c_2$ = {num(c[1])}")
    points(ax, rows, lambda r: r["h"] * 1e3, lambda r: 100 * (r["zeta_star"] / z0 - 1))
    ax.set_xlim(0, 10.4)
    ax.set_xlabel("$h = 1/f$ (ms)", fontsize=9)
    ax.set_ylabel(r"$\zeta^\star / \zeta - 1$ (%)")
    ax.set_title("the damping", fontsize=10.5)
    ax.legend(frameon=False, fontsize=8.5, loc="lower left")
    f_axis(ax)

    # the cells: D* / (D T(h)) against dx, one dot per mesh, the average over h; rings the mesh's own modes
    ax = axes[1]
    ns = sorted(int(k.split("_n")[1]) for k in S if k.startswith(KIND))
    sx = np.array([strip.L / n * 1e3 for n in ns])
    sy = np.array([100 * (S[f"{KIND}_n{n}"][0] - 1) for n in ns])
    ct = np.linalg.lstsq(np.stack([np.ones_like(sx), sx, sx**2], 1), sy, rcond=None)[0]
    run_dx = np.array(sorted({round(r["dx"] * 1e3, 1) for r in rows}))
    th = np.array([S[f"{KIND}_n{int(round(strip.L * 1e3 / d))}"][0] for d in run_dx])
    run = np.array([np.mean([r["D_ratio"] / strip_T(r["h"]) for r in rows if round(r["dx"] * 1e3, 1) == d]) for d in run_dx])
    ax.plot(run_dx, 100 * (th - 1), "o", ms=12, mfc="none", mec=INK, mew=1.2, zorder=2,
            label=f"theory, the mesh's own modes:\n$c_0$ = {num(ct[0])}, $c_1$ = {num(ct[1])}")
    c, r2 = quadratic(run_dx, 100 * (run - 1))
    xd = np.linspace(0, 21, 200)
    ax.plot(xd, c[0] + c[1] * xd + c[2] * xd**2, color=FIT_COLOR, lw=2, ls="--", zorder=1,
            label=f"fit: $c_0 + c_1 \\Delta x + c_2 \\Delta x^2$, $R^2$ = {r2:.4f}\n"
                  f"$c_0$ = {num(c[0])}, $c_1$ = {num(c[1])}, $c_2$ = {num(c[2])}")
    hs_run = sorted({r["h"] for r in rows})
    ax.plot(run_dx, 100 * (run - 1), "o", ms=5, color=RENORM, mec="white", mew=0.6, zorder=3,
            label=f"runs, average over $h$ = {hs_run[0] * 1e3:g} to {hs_run[-1] * 1e3:g} ms")
    ax.set_xlim(0, 21)
    ax.set_xlabel(r"$\Delta x$ (mm)", fontsize=9)
    ax.set_ylabel(r"$D^\star / (D\,T(h)) - 1$ (%)")
    ax.set_title("the cells", fontsize=10.5)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")

    fig.suptitle(f"{ENGINE}" + (", edge equalities for the stretch" if arm == "bend" else "") + ": the pilot's strip",
                 fontsize=11.5, y=0.995)
    drawn = [k for k in DX_COLOR if any(round(r["dx"] * 1e3, 1) == k for r in rows)]
    dots = [plt.Line2D([], [], ls="none", marker="o", ms=DX_SIZE[k], color=DX_COLOR[k], mec="white") for k in drawn]
    fig.legend(dots, [rf"$\Delta x$ = {k:g} mm" for k in drawn], loc="upper center", ncol=len(drawn), frameon=False,
               fontsize=9, bbox_to_anchor=(0.5, 0.945))
    caption = (r"$\zeta^\star$: the damping ratio given to MuJoCo; $\zeta$: the continuum's.  $h$ (ms): the time step; "
               r"$f$ (Hz): steps per second." + "\n"
               r"$D^\star$ (N m): the bending rigidity given to MuJoCo; $D$ (N m): the cloth's; $T(h)$: backward Euler's factor."
               "\n" + r"$\Delta x$ (mm): a cell's side.  $c_i$: the coefficients, in % / ms$^i$ (left) and % / mm$^i$ (right).")
    n_lines = caption.count("\n") + 1
    fig.text(0.5, 0.008, caption, ha="center", fontsize=8.5, color=INK2)
    fig.tight_layout(rect=(0, (0.16 * n_lines + 0.06) / 5.6, 1, 0.92))
    clear_legends(fig)
    for e in ("png", "pdf"):
        fig.savefig(C.RESULTS / f"{name}.{e}", dpi=200)
    plt.close(fig)
    print("wrote", C.RESULTS / f"{name}.png")
    for d_, a_, b_ in zip(run_dx, run, th):
        print(f"  dx {d_:g} mm  D*/(D T): runs {a_:.6f}  theory {b_:.6f}  ({100 * (a_ / b_ - 1):+.4f}%)")


def euler_figure():
    """fig_flow_mjw_euler: D* / (D T(h)) against dx, T symplectic Euler's; one dot per mesh, the average over the
    steps (fractions of the stability limit)."""
    from theory import strip_theory
    S = json.loads((C.RESULTS / "flow_mj" / "strip_S.json").read_text())
    sets = []
    for engine in ("_mj", ""):
        rows = [json.loads(p.read_text()) for p in sorted((C.RESULTS / "flow_mjw").glob(f"strip_{KIND}_euler_n*_f*{engine}.json"))]
        rows = [r for r in rows if r["engine"] == ("mj" if engine else "mjw")]
        for r in rows:
            if not r["misfit"] < MISFIT_MAX:
                print(f"left out: {r['engine']} dx {r['dx'] * 1e3:g} mm, h {r['h'] * 1e3:g} ms, misfit {r['misfit']:.1e}")
        rows = [r for r in rows if r["misfit"] < MISFIT_MAX]
        out = []
        fractions = {}                                   # the fractions of the limit run on each mesh
        for n in sorted({r["n"] for r in rows}, reverse=True):
            sel = [r for r in rows if r["n"] == n]
            fractions[strip.L / n * 1e3] = sorted(r["h_fraction"] for r in sel)
            out.append((strip.L / n * 1e3, float(np.mean([r["D_ratio"] / strip_theory.T_euler(r["h"]) for r in sel])),
                        S[f"{KIND}_n{n}"][0]))
            print(f"  {engine or '_mjw'} dx {out[-1][0]:g} mm: damping read {max(abs(r['zeta_star']) for r in sel):.1e} at most, "
                  f"h {min(r['h'] for r in sel) * 1e3:.3g} to {max(r['h'] for r in sel) * 1e3:.3g} ms")
        sets.append(out)
        if engine:
            mj_fractions = fractions
    if len(sets[0]) < 3:
        print("euler: fewer than three meshes of MuJoCo's runs")
        return
    every = sorted({f for fs in mj_fractions.values() for f in fs})
    short = {d: fs for d, fs in mj_fractions.items() if fs != every}
    dots = (f"runs, average over $h$ = {', '.join(f'{f:g}' for f in every)} of the limit"
            + "".join(f"\n({d:g} mm: {', '.join(f'{f:g}' for f in fs)})" for d, fs in sorted(short.items())))
    caption = D_STAR + "  " + r"$T(h)$: symplectic Euler's factor.  $c_i$ (% / mm$^i$): the coefficients."
    figure("fig_flow_mjw_euler", sets[0], "the pilot's strip", "the mesh's own modes",
           dots, caption, r"$D^\star / (D\,T(h)) - 1$ (%)", percent=True,
           other=sets[1], other_label="runs, MJWarp (float32)", engine="MuJoCo, flex Euler")


def lattice_figure():
    """fig_flow_mjw_trilinear, as strip_figure: the step and the cells.  The step: D* against h, each mesh's runs over
    its run at the smallest step (the modal D* is good to about 1e-5, the size of the effect), the theory the mixed
    step (strip_theory.T_lattice: the faces implicit, the bending explicit), a line per mesh, the faces' share a
    differing.  The cells: D* / T(h) against dx, one dot per mesh, the average over h, rings the lattice's own modes.
    Runs at or over a mesh's limit (the lattice's bending is explicit) are left out."""
    from theory import strip_theory
    use_house_style()
    rows = [json.loads(p.read_text()) for p in sorted((C.RESULTS / "flow_mjw").glob(f"strip_{KIND}_trilinear_n*_mj.json"))]
    T = json.loads((C.RESULTS / "flow_mj" / "strip_S_lattice.json").read_text())   # n -> [D*/D, lumped, torsion, limit, faces]
    for r in rows:
        r["S"], r["limit"], r["a"] = T[f"n{r['n']}"][0], T[f"n{r['n']}"][3], T[f"n{r['n']}"][4]
    for r in rows:
        if not (r["misfit"] < MISFIT_MAX and r["h"] < r["limit"]):
            print(f"left out: dx {r['dx'] * 1e3:g} mm, h {r['h'] * 1e3:g} ms (limit {r['limit'] * 1e3:.3g} ms), misfit {r['misfit']:.1e}")
    rows = [r for r in rows if r["misfit"] < MISFIT_MAX and r["h"] < r["limit"]]
    for n in {r["n"] for r in rows}:
        first = min((r for r in rows if r["n"] == n), key=lambda r: r["h"])
        for r in rows:
            if r["n"] == n:
                r["first"] = first
    w0 = strip.omega_continuum()
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.6))
    for ax in axes:
        style(ax)

    # the step: D* / D*(h_min) against h, the theory T_lattice(h) / T_lattice(h_min) of each mesh
    ax = axes[0]
    h_max = max(r["h"] for r in rows) * 1e3
    ax.axhline(0, color="#e4e3df", lw=1, zorder=0)
    c2 = {}
    for n in sorted({r["n"] for r in rows}):
        sel = [r for r in rows if r["n"] == n]
        a_n, h0 = sel[0]["a"], sel[0]["first"]["h"]
        hs = np.linspace(0, max(r["h"] for r in sel) * 1e3, 100)
        ax.plot(hs, [100 * (strip_theory.T_lattice(x * 1e-3, a_n) / strip_theory.T_lattice(h0, a_n) - 1) for x in hs],
                color=INK, lw=1.4, zorder=1)
        c2[strip.L / n * 1e3] = -100 * w0**2 * (1 / 12 - a_n / 2) / (1 - a_n) * 1e-6     # % per ms^2
    theory_label = ("theory, the faces implicit, the bending explicit:\n$c_2$ = "
                    + ", ".join(num(v) for _, v in sorted(c2.items(), reverse=True))
                    + " (" + ", ".join(f"{d:g}" for d in sorted(c2, reverse=True)) + " mm)")
    ax.plot([], [], color=INK, lw=1.4, label=theory_label)
    y_of = lambda r: 100 * (r["D_ratio"] / r["first"]["D_ratio"] - 1)       # noqa: E731
    h = np.array([r["h"] * 1e3 for r in rows])
    y = np.array([y_of(r) for r in rows])
    A = np.stack([h, h**2], 1)
    c = np.linalg.lstsq(A, y, rcond=None)[0]
    r2 = 1 - np.sum((y - A @ c) ** 2) / np.sum((y - y.mean()) ** 2)
    hs = np.linspace(0, 1.04 * h_max, 200)
    ax.plot(hs, c[0] * hs + c[1] * hs**2, color=FIT_COLOR, lw=2, ls="--", zorder=2,
            label=f"fit: $c_1 h + c_2 h^2$, $R^2$ = {r2:.4f}\n$c_1$ = {num(c[0])}, $c_2$ = {num(c[1])}")
    points(ax, rows, lambda r: r["h"] * 1e3, y_of)
    ax.set_xlim(-0.025 * h_max, 1.04 * h_max)          # room for the dots at the smallest steps
    ax.set_xlabel("$h = 1/f$ (ms)", fontsize=9)
    ax.set_ylabel(r"$D^\star / D^\star_{h_{\min}} - 1$ (%)")
    ax.set_title("the step", fontsize=10.5)
    ax.legend(frameon=False, fontsize=8.5, loc="lower left")
    top = ax.secondary_xaxis("top")
    ticks = [(f, t) for f, t in ((1000, "1k"), (200, "200"), (100, "100"), (50, "50")) if 1e3 / f <= 1.04 * h_max]
    top.set_xticks([1e3 / f for f, _ in ticks])
    top.set_xticklabels([t for _, t in ticks], fontsize=8, color=INK2)
    top.set_xlabel("$f$ (Hz)", fontsize=8, color=INK2, labelpad=2)

    # the cells: D* / (D T(h)) against dx, one dot per mesh, the average over h; rings the lattice's own modes
    ax = axes[1]
    run_dx = np.array(sorted({round(r["dx"] * 1e3, 1) for r in rows}))
    th = np.array([T[f"n{int(round(strip.L * 1e3 / d))}"][0] for d in run_dx])
    run = np.array([np.mean([r["D_ratio"] / strip_theory.T_lattice(r["h"], r["a"]) for r in rows
                             if round(r["dx"] * 1e3, 1) == d]) for d in run_dx])
    ct = quadratic(run_dx, 100 * (th - 1))[0]
    ax.plot(run_dx, 100 * (th - 1), "o", ms=12, mfc="none", mec=INK, mew=1.2, zorder=2,
            label=f"theory, the lattice's own modes:\n$c_0$ = {num(ct[0])}, $c_1$ = {num(ct[1])}")
    c, r2 = quadratic(run_dx, 100 * (run - 1))
    xd = np.linspace(0, 21, 200)
    ax.plot(xd, c[0] + c[1] * xd + c[2] * xd**2, color=FIT_COLOR, lw=2, ls="--", zorder=1,
            label=f"fit: $c_0 + c_1 \\Delta x + c_2 \\Delta x^2$, $R^2$ = {r2:.4f}\n"
                  f"$c_0$ = {num(c[0])}, $c_1$ = {num(c[1])}, $c_2$ = {num(c[2])}")
    ax.plot(run_dx, 100 * (run - 1), "o", ms=5, color=RENORM, mec="white", mew=0.6, zorder=3,
            label="runs, average over $h$ under the mesh's limit")
    ax.set_xlim(0, 21)
    ax.set_xlabel(r"$\Delta x$ (mm)", fontsize=9)
    ax.set_ylabel(r"$D^\star / (D\,T(h)) - 1$ (%)")
    ax.set_title("the cells", fontsize=10.5)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")

    fig.suptitle('MuJoCo, flex discrete, dof="trilinear": the pilot\'s strip', fontsize=11.5, y=0.995)
    drawn = [k for k in DX_COLOR if any(round(r["dx"] * 1e3, 1) == k for r in rows)]
    dots = [plt.Line2D([], [], ls="none", marker="o", ms=DX_SIZE[k], color=DX_COLOR[k], mec="white") for k in drawn]
    fig.legend(dots, [rf"$\Delta x$ = {k:g} mm" for k in drawn], loc="upper center", ncol=len(drawn), frameon=False,
               fontsize=9, bbox_to_anchor=(0.5, 0.945))
    caption = (r"$D^\star$ (N m): the bending rigidity given to each of the lattice's two layers; $D$ (N m): the cloth's; "
               r"$D^\star_{h_{\min}}$: the mesh's run at its smallest $h$." + "\n"
               r"$T(h)$: the factor of the step, the faces implicit and the bending explicit.  $h$ (ms): the time step; "
               r"$f$ (Hz): steps per second." + "\n"
               r"$\Delta x$ (mm): a cell's side.  $c_i$: the coefficients, in % / ms$^i$ (left) and % / mm$^i$ (right).")
    n_lines = caption.count("\n") + 1
    fig.text(0.5, 0.008, caption, ha="center", fontsize=8.5, color=INK2)
    fig.tight_layout(rect=(0, (0.16 * n_lines + 0.06) / 5.6, 1, 0.92))
    clear_legends(fig)
    for e in ("png", "pdf"):
        fig.savefig(C.RESULTS / f"fig_flow_mjw_trilinear.{e}", dpi=200)
    plt.close(fig)
    print("wrote", C.RESULTS / "fig_flow_mjw_trilinear.png")
    for d_, a_, b_ in zip(run_dx, run, th):
        print(f"  dx {d_:g} mm  D*/(D T): runs {a_:.6f}  theory {b_:.6f}  ({100 * (a_ / b_ - 1):+.4f}%)")
    for r in sorted(rows, key=lambda r: (r["dx"], r["h"])):
        print(f"  dx {r['dx'] * 1e3:g} mm h {r['h'] * 1e3:g} ms ({r['h'] / r['limit']:.2f} of the limit): "
              f"D*/D*(h_min) - 1 = {y_of(r):+.5f}%, theory {100 * (strip_theory.T_lattice(r['h'], r['a']) / strip_theory.T_lattice(r['first']['h'], r['a']) - 1):+.5f}%; "
              f"damping read {r['zeta_star']:+.6f}, a w h / 2 {r['a'] * w0 * r['h'] / 2:.6f}")


def star(evals, target):
    """The parameter at which the run reads the target: the last reading, moved by the readings' own slope."""
    (x0, y0), (x1, y1) = evals[-2], evals[-1]
    p = np.log(y1 / y0) / np.log(x1 / x0)
    return x1 * (target / y1) ** (1 / p)


def hang_figures():
    R = C.RESULTS / "flow_mjw"
    load = lambda what: sorted((json.loads(p.read_text()) for p in R.glob(f"hang_{what}_mjw_n*.json")),  # noqa: E731
                               key=lambda r: r["dx"])
    tau = load("tau")
    if tau:
        rows = [(r["dx"] * 1e3, 1e3 * star(r["evals"], r["target"]), 1e3 * r["tau_theory"]) for r in tau]
        caption = (r"$\tau^\star$ (ms): the time constant of the edge equalities' solref.  $\Delta x$ (mm): a cell's side." + "\n"
                   r"$c_0$ (ms), $c_1$ (ms / mm), $c_2$ (ms / mm$^2$): the coefficients.")
        figure("fig_flow_mjw_solref", rows, "the edge equalities' time constant", "the statics of the same mesh",
               "runs", caption, r"$\tau^\star$ (ms)")
    box = load("box")
    if box:
        rows = [(r["dx"] * 1e3, 1e3 * star(r["evals"], r["target"]), 1e3 * r["box_theory"]) for r in box]
        caption = ("inertiabox$^\\star$ (mm): the half side of every vertex's inertia box.  $\\Delta x$ (mm): a cell's side.\n"
                   r"$c_0$ (mm), $c_1$ (dimensionless), $c_2$ (1 / mm): the coefficients.")
        figure("fig_flow_mjw_inertiabox", rows, "the vertices' inertia box in air", "the fluid model on the same mesh",
               "runs", caption, r"inertiabox$^\star$ (mm)")


def lift_fits(method, engine="mjw"):
    """n -> (D* / D at which the runs' area under the lifted rag is the heavy elastica's, the jaws' height over the
    settled rag), from the scan of the rigidity on each mesh (plot_genesis.lift_fits).  engine: "mjw", or "mj" for
    MuJoCo 4.0.0 (float64)."""
    import functools
    from theory import rag
    from runs import mjw_lift as ML
    elastica = functools.lru_cache(None)(lambda z_um: rag.elastica(Z=z_um * 1e-6)[1])
    scans = {}
    for p in sorted(ML.OUT.glob(f"{method}_n*_k*.json")):
        r = json.loads(p.read_text())
        if r["engine"] == engine and r["speed"] > AT_REST:
            print(f"lift {p.stem}: not at rest, its fastest vertex at {r['speed']:.2g} m/s: left out")
        elif r["engine"] == engine:
            area = r["lifted_tail"]           # the mean of the last four readings: the hanging rag still sways a little
            scans.setdefault(r["n"], []).append((r["k"], area / elastica(round(r["Z"] * 1e6)), r["Z"]))
    out = {}
    for n, scan in sorted(scans.items()):
        k, a, Z = np.array(sorted(scan)).T
        if a.min() <= 1 <= a.max():
            out[n] = (float(np.exp(np.interp(0.0, np.log(a), np.log(k)))), float(Z.mean()))
        else:
            print(f"lift {method} n {n}: the scan does not reach the elastica's area ({a.min():.4f} to {a.max():.4f})")
    return out


def lift_figures():
    """The lift's runs are MuJoCo 4.0.0's (float64, on the CPU), the model MJWarp runs; MJWarp's, where there are any,
    are drawn as hollow dots."""
    from runs import mjw_lift as ML
    for method, name, how in (("membrane", "fig_lift_mjw_discrete", "elastic membrane"),
                              ("edge", "fig_lift_mjw_edge", "edge equalities for the stretch"),
                              ("euler", "fig_lift_mjw_euler", None)):
        sets = []
        for engine in ("mj", "mjw"):
            rows = []
            for n, (k_fit, Z) in lift_fits(method, engine).items():
                p = ML.OUT / f"theory_{'membrane' if method == 'euler' else method}_n{n}.json"   # Euler: the same model at rest
                if not p.exists():
                    print(f"lift {method} n {n}: no theory yet (python runs/mjw_lift.py theory --method {method} --n {n} --ks ...)")
                    continue
                th = json.loads(p.read_text())
                assert abs(th["Z"] / Z - 1) < 1e-4, f"the theory's Z {th['Z']} is not the runs' {Z}"
                rows.append((C.RAG_SIDE / n * 1e3, k_fit, th["k"]))
            sets.append(rows)
        if len(sets[0]) < 3:
            continue
        caption = D_STAR + "  " + r"$c_i$ (% / mm$^i$): the coefficients."
        figure(name, sets[0], f"the lift, {how}" if how else "the lift", "the same mesh in equilibrium",
               "runs, one fit per mesh", caption, r"$D^\star / D - 1$ (%)", percent=True, other=sets[1],
               other_label="runs, MJWarp (float32)", engine="MuJoCo, flex Euler" if method == "euler" else "MuJoCo, flex discrete")


if __name__ == "__main__":
    targets = {"strip": strip_figure, "edge": lambda: strip_figure("bend"), "euler": euler_figure,
               "trilinear": lattice_figure, "hang": hang_figures, "lift": lift_figures}
    for w in sys.argv[1:] or ["strip", "edge", "euler", "trilinear", "hang", "lift"]:
        targets[w]()

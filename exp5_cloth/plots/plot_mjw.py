"""MuJoCo's flex with `discrete`, in MJWarp (MuJoCo float64 for the drape): the parameter each mesh or step needs,
against dx or h.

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
fig_lift_mjw_discrete, fig_lift_mjw_edge:  the lift (mjw_lift.py), with the elastic membrane and with edge
                        equalities.  D* at which the area under the lifted rag is the heavy elastica's, from a scan
                        of the rigidity on each mesh; theory, the same lift in equilibrium on the same mesh.  With
                        edge equalities MJWarp takes hours a run at 5 and 2.5 mm: hollow dots, MuJoCo (float64).

fig_drape_mj_discrete, fig_drape_mj_edge:  the drape (mj_drape.py), in MuJoCo 4.0.0 (float64).  D* at which the
                        mean drape coefficient over random placements is the finest mesh's at the strip's D*; theory,
                        the strip's.

  python plots/plot_mjw.py [strip edge hang lift drape]     # every figure from the stored files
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
ENGINE = "MuJoCo Warp 4.0.0 (float32), flex discrete"
SIZE = (6.4, 6.0)                              # inches, as plot_genesis.py's
BOTTOM = (0.16 * 6 + 0.06) / SIZE[1]           # room for a caption of six lines (seven: the drape's)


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


def figure(name, rows, what, theory_label, dots_label, caption, ylabel, percent=False, fit=True, other=(),
           other_label=None, yerr=None, engine=None):
    """plot_genesis.py's figure.  rows: [(dx in mm, the parameter from the runs, the theory's)], drawn in its own
    units, or with percent as 100 (value - 1), a ratio to the true parameter.  fit: draw the fit to the dots.
    other: rows from another engine on meshes these runs do not reach, drawn as hollow dots under other_label; the
    fit and the agreement in the title take both kinds.  yerr: dx (mm) -> one standard error of the run's value, as
    a fraction of it, drawn as a bar.  engine: the title's first line, if not MJWarp's."""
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
    if fit:
        c, r2 = quadratic(ax_, val(a_run))
        xd = np.linspace(0, ax_.max() * 1.05, 200)
        ax.plot(xd, c[0] + c[1] * xd + c[2] * xd ** 2, color=FIT_COLOR, lw=2, ls="--", zorder=1,
                label=f"fit: $c_0 + c_1 \\Delta x + c_2 \\Delta x^2$, $R^2$ = {r2:.4f}\n"
                      f"$c_0$ = {num(c[0])}, $c_1$ = {num(c[1])}, $c_2$ = {num(c[2])}")
    if yerr:
        ax.errorbar(dx, val(v_run), yerr=[(100 if percent else 1) * v * yerr[d] for d, v in zip(dx, v_run)], fmt="none",
                    ecolor=RENORM, elinewidth=1.2, capsize=3, zorder=3)
    ax.plot(dx, val(v_run), "o", ms=5, color=RENORM, mec="white", mew=0.6, zorder=4, label=dots_label)
    if len(ox):
        ax.plot(ox, val(o_run), "o", ms=5, mfc="white", mec=RENORM, mew=1.2, zorder=3, label=other_label)
    tx, v_run_all, v_th_all = ax_, a_run, a_th
    worst = 100 * np.abs(v_run_all / v_th_all - 1).max()
    ax.set_xlim(0, tx.max() * 1.05)
    ax.set_xlabel(r"$\Delta x$ (mm)", fontsize=9)
    ax.set_ylabel(ylabel)
    within = f"{worst:.0f}%" if worst >= 10 else f"{worst:.2g}%" if worst >= 0.01 else f"{worst:.0e}%"
    verdict = f"runs within {within} of the theory" if fit or worst < 5 else f"runs up to {within} off the theory"
    ax.set_title(f"{engine or ENGINE}:\n{what}, {verdict}", fontsize=10.5)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    fig.text(0.5, 0.008, caption, ha="center", fontsize=8.5, color=INK2)
    fig.tight_layout(rect=(0, max(BOTTOM, (0.16 * (caption.count("\n") + 1) + 0.06) / SIZE[1]), 1, 1))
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
    worst = max(abs(r["zeta_star"] / r["theory_zeta"] - 1) for r in rows)
    ax.set_xlim(0, 10.4)
    ax.set_xlabel("$h = 1/f$ (ms)", fontsize=9)
    ax.set_ylabel(r"$\zeta^\star / \zeta - 1$ (%)")
    ax.set_title(f"the damping\nruns within {100 * worst:.2g}% of the theory", fontsize=10.5)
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
    worst = np.abs(run / th - 1).max()
    ax.set_xlim(0, 21)
    ax.set_xlabel(r"$\Delta x$ (mm)", fontsize=9)
    ax.set_ylabel(r"$D^\star / (D\,T(h)) - 1$ (%)")
    ax.set_title(f"the cells\nruns within {100 * worst:.2g}% of the theory", fontsize=10.5)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")

    fig.suptitle(f"{ENGINE} (backward Euler, linearized; $\\beta K$ damping)"
                 + (", edge equalities for the stretch" if arm == "bend" else "") + ": the pilot's strip", fontsize=11.5, y=0.995)
    drawn = [k for k in DX_COLOR if any(round(r["dx"] * 1e3, 1) == k for r in rows)]
    dots = [plt.Line2D([], [], ls="none", marker="o", ms=DX_SIZE[k], color=DX_COLOR[k], mec="white") for k in drawn]
    fig.legend(dots, [rf"$\Delta x$ = {k:g} mm" for k in drawn], loc="upper center", ncol=len(drawn), frameon=False,
               fontsize=9, bbox_to_anchor=(0.5, 0.945))
    caption = (r"$D^\star$ (N m): the bending rigidity given to MuJoCo so that a clamped "
               f"{strip.L * 100:g} x {strip.W * 100:g} cm strip's first mode has the continuum's frequency, "
               f"{w0 / 2 / np.pi:.2f} Hz at $D$ = 5 $\\mu$N m."
               "\n" + r"$\zeta^\star$ (dimensionless): the damping ratio given through $\beta = 2\zeta^\star/\omega$ so that "
               f"the mode decays as the continuum's, $\\zeta$ = {z0:g}." + "\n"
               r"Theory: $D^\star = D\,S(\Delta x)\,T(h)$, $S$ from the lowest mode of the same mesh (equal vertex masses), "
               r"an eigenproblem; $T - 1 < 0.3\%$ up to 20 ms." + "\n"
               r"$\zeta^\star = \zeta - \omega h/2 + \zeta(\omega h)^2/12$: backward Euler on one mode.  "
               "Mesh: alternating diagonals."
               + ("  Every edge's length a soft equality, solref 0.02 s." if arm == "bend" else ""))
    for d_ in run_dx:
        have = sorted({r["h"] for r in rows if round(r["dx"] * 1e3, 1) == d_})
        if len(have) < len(hs_run):
            caption += f"\nAt $\\Delta x$ = {d_:g} mm, $h$ = " + " and ".join(f"{v * 1e3:g}" for v in have) + " ms only."
    if out:
        caption += (f"\nLeft out: $\\Delta x$ = {out[0]['dx'] * 1e3:g} mm, where the fit does not converge in float32 (misfit "
                    + " and ".join(f"{r['misfit']:.0e}" for r in out) + ").")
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


def star(evals, target):
    """The parameter at which the run reads the target: the last reading, moved by the readings' own slope."""
    (x0, y0), (x1, y1) = evals[-2], evals[-1]
    p = np.log(y1 / y0) / np.log(x1 / x0)
    return x1 * (target / y1) ** (1 / p)


def hang_figures():
    from engines import hang
    from runs import mjw_hang as MH
    R = C.RESULTS / "flow_mjw"
    load = lambda what: sorted((json.loads(p.read_text()) for p in R.glob(f"hang_{what}_mjw_n*.json")),  # noqa: E731
                               key=lambda r: r["dx"])
    sheet = f"{hang.L * 100:g} x {hang.W * 100:g} cm sheet"
    tau = load("tau")
    if tau:
        rows = [(r["dx"] * 1e3, 1e3 * star(r["evals"], r["target"]), 1e3 * r["tau_theory"]) for r in tau]
        caption = (r"$\tau^\star$ (ms): the time constant of the edge equalities' solref at which a " + sheet
                   + " hanging from\nits top edge stretches " + f"{100 * tau[0]['target']:g}% under its own weight "
                   f"($\\rho_A$ = {C.RHO_A:g} kg/m$^2$); MuJoCo's default is 20 ms at every $\\Delta x$.\n"
                   r"Theory: the statics of the same mesh, each edge a spring of force $K d^2 r / ((1 - d) \hat A)$:" + "\n"
                   r"$r$ (m) its residual, $K = 1/(d_\mathrm{max}\tau)^2$, $d(r)$ solimp's impedance (0.9 to 0.95 over 1 mm),"
                   "\n" + r"$\hat A$ (1/kg) the inverse of a vertex's mass.  Grid mesh, $h$ = " + f"{tau[0]['h'] * 1e3:g} ms; the stretch "
                   f"is read {MH.REST:g} s\nafter the settle's joint damping is taken off.")
        figure("fig_flow_mjw_solref", rows, "the edge equalities' time constant", "the statics of the same mesh",
               f"runs, {len(rows)} meshes", caption, r"$\tau^\star$ (ms)")
    box = load("box")
    if box:
        rows = [(r["dx"] * 1e3, 1e3 * star(r["evals"], r["target"]), 1e3 * r["box_theory"]) for r in box]
        caption = ("inertiabox$^\\star$ (mm): the half side $b$ of every vertex's inertia box at which air adds "
                   f"{box[0]['target']:g} to the damping\nratio of the " + sheet + f"'s first swing ({MH.AMP_DRAG * 100:g} cm at the "
                   f"bottom edge; air {MH.AIR['density']:g} kg/m$^3$, {MH.AIR['viscosity']:g} Pa s;\nsolref at $\\tau^\\star$); "
                   "MuJoCo's default is 5 mm at every $\\Delta x$.\n"
                   r"Theory: MuJoCo's inertia-box fluid model on the same mesh, per vertex the drag" + "\n"
                   r"$3\pi\mu(2b)\,v + \rho(2b)^2|v|v/2$, on the mesh's own swing mode, its amplitude decaying over" + "\n"
                   f"the four periods the run is read.  Grid mesh, $h$ = {box[0]['h'] * 1e3:g} ms.")
        figure("fig_flow_mjw_inertiabox", rows, "the vertices' inertia box in air", "the fluid model on the same mesh",
               f"runs, {len(rows)} meshes", caption, r"inertiabox$^\star$ (mm)")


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
        if r["engine"] == engine:
            # the area at rest: from a wide start the mean of the readings from 0.6 s on (the rag is at rest by 0.5 s;
            # the CG solver, used where MJWarp's Newton fails, leaves a jitter)
            tail = [a_ for _, t_, a_, _ in r["trace"] if t_ >= 0.6] if r.get("start") == "wide" else []
            area = float(np.mean(tail)) if tail else r["lifted"]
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
    from runs import mjw_lift as ML
    for method, name, how in (("membrane", "fig_lift_mjw_discrete", "elastic membrane"),
                              ("edge", "fig_lift_mjw_edge", "edge equalities for the stretch")):
        rows, fits = [], lift_fits(method)
        for n, (k_fit, Z) in fits.items():
            p = ML.OUT / f"theory_{method}_n{n}.json"
            if not p.exists():
                print(f"lift {method} n {n}: no theory yet (python runs/mjw_lift.py theory --method {method} --n {n} --ks ...)")
                continue
            th = json.loads(p.read_text())
            assert abs(th["Z"] / Z - 1) < 1e-4, f"the theory's Z {th['Z']} is not the runs' {Z}"
            rows.append((C.RAG_SIDE / n * 1e3, k_fit, th["k"]))
        if len(rows) < 3:
            continue
        # where MJWarp takes hours a run (edge equalities at 5 and 2.5 mm): MuJoCo 4.0.0 (float64), the same scan
        other = [(C.RAG_SIDE / n * 1e3, k_fit, json.loads((ML.OUT / f"theory_{method}_n{n}.json").read_text())["k"])
                 for n, (k_fit, _) in lift_fits(method, "mj").items() if n not in fits]
        membrane = ("its Saint Venant-Kirchhoff membrane" if method == "membrane" else
                    "its edge equalities as springs (solref 20 ms x $\\Delta x$ / 8 cm)")
        caption = (r"$D^\star$ (N m): the bending rigidity given to MuJoCo so that the area under the lifted rag is the heavy"
                   "\n" + f"elastica's for $D$ = 5 $\\mu$N m, the jaws holding its edge {ML.Z_LIFT * 100:g} cm up; 30 x 30 cm, "
                   r"$\rho_A$ = 0.2 kg/m$^2$, at rest" + "\non a frictionless table.  Runs: two rigidities 2 % either side on "
                   "each mesh, settled.\n"
                   "Theory: the same lift solved for equilibrium on the same mesh, with MuJoCo's cotangent bending,\n"
                   f"{membrane}, equal vertex masses\n"
                   "and the table's soft contact (solref 20 ms).  Mesh: alternating diagonals.")
        figure(name, rows, f"the lift, {how}", "the same mesh in equilibrium", "runs, one fit per mesh", caption,
               r"$D^\star / D - 1$ (%)", percent=True, other=other,
               other_label="MuJoCo 4.0.0 (float64), where MJWarp takes hours")


def drape_figures():
    """The drape (mj_drape.py), in MuJoCo 4.0.0 (float64): MJWarp cannot run it (README, section 3)."""
    from runs import mj_drape as MD
    from theory.rag import DISC_R
    for stretch, name, how in (("membrane", "fig_drape_mj_discrete", "elastic membrane"),
                               ("edge", "fig_drape_mj_edge", "edge equalities for the stretch")):
        rows = MD.fits(stretch)
        if len(rows) < 3:
            print(f"drape {stretch}: {len(rows)} meshes only")
            continue
        (dx_ref, _, se_ref, _, _), rows = rows[-1], rows[:-1]        # the finest mesh, the last, is the reference
        caption = (r"$D^\star$ (N m): the bending rigidity given to MuJoCo so that the rag's mean drape coefficient is the"
                   f"\n{dx_ref:g} mm mesh's at the strip's $D^\\star$ (its standard error: {100 * se_ref:.1f}% of $D^\\star$, "
                   "which moves every dot together).\n"
                   f"30 x 30 cm rag dropped on a {2 * DISC_R * 100:g} cm disc (Garcia-Camacho et al.), frictionless, its centre held;\n"
                   r"$\rho_A$ = 0.2 kg/m$^2$, $D$ = 5 $\mu$N m.  The rag folds in more than one way: a run is one placement" + "\n"
                   "(start heights random in 0 to 0.1 mm); a mesh's reading is its mean over 16 placements at\n"
                   r"1, 1.5, 2.2 $D$ each (8 on the reference), coefficient $\propto D^{1/3}$.  Bars: one standard error." + "\n"
                   "Theory: the pilot's strip with the same vertex masses, lumped by area.")
        figure(name, [(dx, k, th) for dx, k, _, th, _ in rows], f"the drape, {how}", "the pilot's strip",
               "runs, the mean over the placements", caption,
               r"$D^\star / D - 1$ (%)", percent=True, fit=False, yerr={dx: se for dx, _, se, _, _ in rows},
               engine="MuJoCo 4.0.0 (float64), flex discrete")


if __name__ == "__main__":
    targets = {"strip": strip_figure, "edge": lambda: strip_figure("bend"), "hang": hang_figures, "lift": lift_figures,
               "drape": drape_figures}
    for w in sys.argv[1:] or ["strip", "edge", "hang", "lift", "drape"]:
        targets[w]()

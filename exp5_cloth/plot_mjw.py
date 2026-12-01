"""The pilot in MuJoCo Warp 4.0.0, flex `discrete`: the parameter each mesh or step needs, against dx or h.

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

  python plot_mjw.py [strip hang]
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import common as C  # noqa: E402
import strip  # noqa: E402
from figures import FIT_COLOR, INK, INK2, RENORM, clear_legends, num, style, use_house_style  # noqa: E402

KIND = "alternating"
DX_COLOR = {20.0: "#86b6ef", 10.0: "#5598e7", 5.0: "#2a78d6", 2.5: "#104281"}
DX_SIZE = {20.0: 11.0, 10.0: 9.0, 5.0: 7.0, 2.5: 5.0}   # rings where they coincide
MISFIT_MAX = 1e-4      # float32: the fit stops near 1e-6
ENGINE = "MuJoCo Warp 4.0.0 (float32), flex discrete"
SIZE = (6.4, 6.0)                              # inches, as plot_genesis.py's
BOTTOM = (0.16 * 6 + 0.06) / SIZE[1]           # room for a caption of six lines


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


def figure(name, rows, what, theory_label, dots_label, caption, ylabel):
    """plot_genesis.py's figure for a parameter in its own units.  rows: [(dx in mm, the parameter from the runs,
    the theory's)]."""
    dx, y_run, y_th = (np.array(v, float) for v in zip(*sorted(rows)))
    use_house_style()
    fig, ax = plt.subplots(figsize=SIZE)
    style(ax)
    theory_c = quadratic(dx, y_th)[0]
    ax.plot(dx, y_th, "o", ms=12, mfc="none", mec=INK, mew=1.2, zorder=2,
            label=f"theory, {theory_label}:\n$c_0$ = {num(theory_c[0])}, $c_1$ = {num(theory_c[1])}")
    c, r2 = quadratic(dx, y_run)
    xd = np.linspace(0, dx.max() * 1.05, 200)
    ax.plot(xd, c[0] + c[1] * xd + c[2] * xd ** 2, color=FIT_COLOR, lw=2, ls="--", zorder=1,
            label=f"fit: $c_0 + c_1 \\Delta x + c_2 \\Delta x^2$, $R^2$ = {r2:.4f}\n"
                  f"$c_0$ = {num(c[0])}, $c_1$ = {num(c[1])}, $c_2$ = {num(c[2])}")
    ax.plot(dx, y_run, "o", ms=5, color=RENORM, mec="white", mew=0.6, zorder=3, label=dots_label)
    worst = 100 * np.abs(y_run / y_th - 1).max()
    ax.set_xlim(0, dx.max() * 1.05)
    ax.set_xlabel(r"$\Delta x$ (mm)", fontsize=9)
    ax.set_ylabel(ylabel)
    within = f"{worst:.0f}%" if worst >= 10 else f"{worst:.2g}%" if worst >= 0.01 else f"{worst:.0e}%"
    ax.set_title(f"{ENGINE}:\n{what}, runs within {within} of the theory", fontsize=10.5)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    fig.text(0.5, 0.008, caption, ha="center", fontsize=8.5, color=INK2)
    fig.tight_layout(rect=(0, BOTTOM, 1, 1))
    clear_legends(fig)
    for ext in ("png", "pdf"):
        fig.savefig(C.RESULTS / f"{name}.{ext}", dpi=200)
    plt.close(fig)
    print("wrote", C.RESULTS / f"{name}.png")
    for d, a_, b_ in zip(dx, y_run, y_th):
        print(f"  dx {d:.3g} mm  runs {a_:.5g}  theory {b_:.5g}  ({100 * (a_ / b_ - 1):+.3f}%)")


def strip_T(h):
    import strip_theory
    return strip_theory.T(h)[0]


def strip_figure():
    use_house_style()
    rows = [json.loads(p.read_text()) for p in sorted((C.RESULTS / "flow_mjw").glob(f"strip_{KIND}_discrete_*.json"))]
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

    fig.suptitle(f"{ENGINE} (backward Euler, linearized; $\\beta K$ damping): the pilot's strip", fontsize=11.5, y=0.995)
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
               "Mesh: alternating diagonals.")
    if out:
        caption += (f"\nLeft out: $\\Delta x$ = {out[0]['dx'] * 1e3:g} mm, where the fit does not converge in float32 (misfit "
                    + " and ".join(f"{r['misfit']:.0e}" for r in out) + ").")
    n_lines = caption.count("\n") + 1
    fig.text(0.5, 0.008, caption, ha="center", fontsize=8.5, color=INK2)
    fig.tight_layout(rect=(0, (0.16 * n_lines + 0.06) / 5.6, 1, 0.92))
    clear_legends(fig)
    for e in ("png", "pdf"):
        fig.savefig(C.RESULTS / f"fig_flow_mjw_discrete.{e}", dpi=200)
    plt.close(fig)
    print("wrote", C.RESULTS / "fig_flow_mjw_discrete.png")


def star(evals, target):
    """The parameter at which the run reads the target: the last reading, moved by the readings' own slope."""
    (x0, y0), (x1, y1) = evals[-2], evals[-1]
    p = np.log(y1 / y0) / np.log(x1 / x0)
    return x1 * (target / y1) ** (1 / p)


def hang_figures():
    import hang
    import mjw_hang as MH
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


if __name__ == "__main__":
    for w in sys.argv[1:] or ["strip", "hang"]:
        {"strip": strip_figure, "hang": hang_figures}[w]()

"""Figures of step 0a in MuJoCo: the strip's D* and zeta*, the hanging sheet's mode 1.

  uv run python plot_flow.py      # results/fig_flow_strip_mj.{png,pdf}, fig_flow_hang_mj.{png,pdf}
"""

import glob
import json
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))
import figures as F  # noqa: E402

import common as C  # noqa: E402
import strip  # noqa: E402
import strip_theory  # noqa: E402

R = C.RESULTS / "flow_mj"
MESH_COLOR = {"grid": F.MEASURED, "alternating": F.RENORM, "unstructured": F.IDENT}


def load(prefix):
    out = [json.load(open(f)) for f in sorted(glob.glob(str(R / f"{prefix}_*.json")))]
    return [r for r in out if isinstance(r, dict) and "kind" in r]


def strip_figure():
    pts = [r for r in load("strip") if "D_ratio" in r and r["integrator"] == "discrete"
           and np.isfinite(r.get("misfit", np.nan)) and r["misfit"] < 1e-3]
    S = json.loads((R / "strip_S.json").read_text())
    F.use_house_style()
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.8))
    # left: D*/D against dx at the smallest step, with S(dx) from the mesh's own modes
    for kind, col in MESH_COLOR.items():
        ns = sorted({int(k.split("_n")[1]) for k in S if k.startswith(kind)})
        dx = np.array([strip.L / n for n in ns])
        a.plot(dx * 100, [S[f"{kind}_n{n}"][0] for n in ns], "o", color=col, ms=10, mfc="none", mew=1.4,
               label=f"{kind}: S from the mesh's own mode")
        sel = sorted([r for r in pts if r["kind"] == kind and r["h"] == 1e-3], key=lambda r: r["dx"])
        if sel:
            a.plot([r["dx"] * 100 for r in sel], [r["D_ratio"] for r in sel], ".", ms=6, color=col,
                   label=f"{kind}: fits, h = 1 ms, both arms")
    a.set_xlabel(r"$\Delta x$ (cm)")
    a.set_ylabel(r"$D^\star / D$")
    a.set_xlim(0, None)
    a.set_title(r"$D^\star/D = S(\Delta x)\,T(h)$ to 5e-5; $T - 1 < 0.3\,\%$", fontsize=10)
    F.style(a)
    a.legend(fontsize=6.5, frameon=False, loc="upper left")
    # right: zeta* against h, every dx and mesh, with backward Euler's theory
    hs = np.linspace(0, 0.021, 50)
    b.plot(hs * 1e3, [strip_theory.T(h)[1] for h in hs], "-", color=F.INK2, lw=1.6,
           label=r"theory: $\zeta - \omega h/2 + \zeta (\omega h)^2/12$")
    for kind, col in MESH_COLOR.items():
        sel = [r for r in pts if r["kind"] == kind]
        b.plot([r["h"] * 1e3 for r in sel], [r["zeta_star"] for r in sel], "o", ms=6, mfc="none",
               mec=col, mew=1.2, label=f"{kind}: fits, all dx, both arms")
    b.set_xlabel("h (ms)")
    b.set_ylabel(r"$\zeta^\star = \beta^\star \omega_1 / 2$")
    b.set_title("damping: backward Euler's own, whatever the mesh", fontsize=10)
    F.style(b)
    b.legend(fontsize=6.5, frameon=False, loc="lower left")
    fig.text(0.01, 0.005, "Clamped strip 10 x 4 cm, first mode 0.32 Hz, zeta 0.05; MuJoCo 4.0.0, discrete, "
             "beta K damping; fits on 0.25 to 2 cm cells.",
             fontsize=7, color=F.INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(C.RESULTS / f"fig_flow_strip_mj.{ext}", dpi=200)


def hang_figure():
    pts = [r for r in load("hang") if r["mode"] == 1 and r["kind"] == "grid"]
    strain = json.loads((R / "hang_chain_strain.json").read_text())
    F.use_house_style()
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.8))
    w0 = pts[0]["omega0"]
    hs = np.linspace(0, 0.021, 50)
    a.plot(hs * 1e3, w0 * hs / 2, "-", color=F.INK2, lw=1.6, label=r"backward Euler: $\omega h / 2$")
    for arm, col, lab in (("stretch", F.MEASURED, "elastic membrane (stretch)"),
                          ("chain", F.RENORM, "edge equalities")):
        sel = [r for r in pts if r["arm"] == arm and r["n"] <= 20]
        a.plot([r["h"] * 1e3 for r in sel], [r["zeta"] for r in sel], "o", ms=6, mfc="none",
               mec=col, mew=1.2, label=f"{lab}, dx 2 to 8 cm")
    a.set_xlabel("h (ms)")
    a.set_ylabel(r"$\zeta$ of the first swing mode")
    a.set_title(r"elastic membrane: $\zeta = \omega h/2$, and $\beta$ cannot remove it", fontsize=10)
    F.style(a)
    a.legend(fontsize=7, frameon=False, loc="upper left")
    for arm, col, lab in (("stretch", F.MEASURED, "elastic membrane"),
                          ("chain", F.RENORM, "edge equalities, solref 0.02 s")):
        sel = sorted([r for r in pts if r["arm"] == arm and r["h"] == 1e-3], key=lambda r: r["dx"])
        b.plot([r["dx"] * 100 for r in sel], [r["omega"] for r in sel], "o-", ms=6, color=col,
               mfc="none", mew=1.2, lw=1.2, label=lab)
    tau = json.loads((R / "hang_tau_omega.json").read_text()) if (R / "hang_tau_omega.json").exists() else None
    if tau:
        b.plot([v[0] * 100 for v in tau], [v[1] for v in tau], "s--", ms=6, color=F.IDENT, mfc="none",
               mew=1.2, lw=1.2, label="edge equalities, solref 0.02 s x (dx / 8 cm)")
    b.axhline(1, color=F.INK2, lw=0.8)
    b.set_xlabel("dx (cm)")
    b.set_ylabel(r"$\omega_1 / \omega_1^{\rm continuum}$ at h = 1 ms")
    b.set_title(r"edge equalities stretch as $\Delta x^{-2}$; solref $\propto \Delta x$ fixes it", fontsize=10)
    F.style(b)
    b.legend(fontsize=7, frameon=False, loc="lower right")
    s = ", ".join(f"{strain[f'n{n}_tau20.00ms'] * 100:.1f}" for n in (5, 10, 20, 40))
    fig.text(0.01, 0.005, f"Sheet 40 x 20 cm hanging from its top edge, mode 1 at 0.95 Hz.  Strain under its "
             f"own weight with solref 0.02 s at dx 8, 4, 2, 1 cm: {s} %.", fontsize=7, color=F.INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(C.RESULTS / f"fig_flow_hang_mj.{ext}", dpi=200)


if __name__ == "__main__":
    strip_figure()
    hang_figure()

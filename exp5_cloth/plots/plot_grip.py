"""The pinch and the wipe (theory/grip.py; runs/grip.py, engines/genesis_grip.py): fig_grip and the table of the README.

fig_grip, three panels against the step h, each engine and contact setting a line (the 5 mm mesh; the 10 and 2.5 mm
meshes faint):
  (a) the pinch's holding force (the ramp's pull applied in the step at whose end the pinched end has first slipped
      1 mm) over Coulomb's 2 mu N;
  (b) the pinch's creep at half Coulomb's force, mm/s, fitted over the last 3 of 8 s (an operational reading: the slow
      ones are not yet steady); a run whose end moved 30 mm (the proxy for "out of the pads") drawn on the top edge;
      dotted, Genesis's creep law eps_v (1 - sqrt(1 - 1/2)); thin dashed, MuJoCo's soft-friction law of the two
      elliptic settings with impratio (runs/grip.creep_law) from the contact rows at the end of each 8 s run (the law
      moves as the rows do; the 20 s runs read theirs to 1e-4);
  (c) the wipe at 10 cm/s: the standard deviation (RMS about the mean) of the plate's vertical force, over its weight.
results/grip/summary.json: every reading by engine, setting, dx and h, and the comparison with Herz and Kyosev 2024
(Table 2, transcribed below: the holding force of 16 fabrics in one silicone finger gripper and their static
friction on its silicone; the clamping force is not given).

  python plots/plot_grip.py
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
from theory import grip as GR  # noqa: E402
from figures import INK2, clear_legends, style, use_house_style  # noqa: E402

DATA = C.RESULTS / "grip"
HERZ = {  # material: (holding force N, static friction on the silicone finger), Herz and Kyosev 2024, Table 2
    "PO1": (2.73, 1.02), "PG1": (2.30, 1.25), "PG2": (2.87, 1.28), "R1": (2.17, 1.12), "BU1": (1.75, 0.86),
    "KG1": (1.75, 1.00), "KG2": (2.06, 1.16), "KG3": (2.40, 1.19), "KG4": (2.02, 1.08), "KG5": (1.71, 0.92),
    "KG6": (2.48, 0.95), "KG7": (1.98, 0.91), "KG8": (1.97, 0.95), "KG9": (2.40, 1.28), "KG10": (2.23, 1.14),
    "KG11": (2.30, 1.18)}
LINES = {   # (engine, setting): (label, colour, line style, marker)
    ("mj", "default"): ("MuJoCo, default", "#b8b6b0", "-", "o"),
    ("mj", "d0.99"): ("MuJoCo, \N{GREEK SMALL LETTER TAU} = 2h, d = 0.99", "#9cc3ef", "-", "o"),
    ("mj", "d0.999"): ("MuJoCo, \N{GREEK SMALL LETTER TAU} = 2h, d = 0.999", "#5b9be6", "-", "o"),
    ("mj", "d0.999_ell"): ("MuJoCo, \N{GREEK SMALL LETTER TAU} = 2h, d = 0.999, elliptic", "#2a78d6", "-", "s"),
    ("mj", "d0.999_ir"): ("MuJoCo, \N{GREEK SMALL LETTER TAU} = 2h, d = 0.999, impratio 10 h/ms", "#155196", "-", "o"),
    ("mj", "d0.999_ir_ell"): ("MuJoCo, \N{GREEK SMALL LETTER TAU} = 2h, d = 0.999, impratio 10 h/ms, elliptic",
                              "#0b2f5c", "-", "s"),
    ("mj", "t10_ell"): ("MuJoCo, \N{GREEK SMALL LETTER TAU} = 10 ms, d = 0.999, impratio 50, elliptic", "#1baf7a",
                        "-", "s"),
    ("mjw", "default"): ("MJWarp (merged), default", "#b8b6b0", "--", "o"),
    ("mjw", "d0.999_ir"): ("MJWarp (merged), \N{GREEK SMALL LETTER TAU} = 2h, d = 0.999, impratio 10 h/ms", "#155196",
                           "--", "o"),
    ("mjw", "d0.999_ir_ell"): ("MJWarp (merged), \N{GREEK SMALL LETTER TAU} = 2h, d = 0.999, impratio 10 h/ms, "
                               "elliptic", "#0b2f5c", "--", "s"),
    ("mjw", "t10_ell"): ("MJWarp (merged), \N{GREEK SMALL LETTER TAU} = 10 ms, ..., elliptic", "#1baf7a", "--", "s"),
    ("mjw0", "t10_ell"): ("MJWarp (not merged), \N{GREEK SMALL LETTER TAU} = 10 ms, ..., elliptic", "#0d6b4a", "-.", "^"),
    ("gs", "default"): ("Genesis, default (d\N{LATIN SMALL LETTER DOTLESS I}\N{COMBINING CIRCUMFLEX ACCENT} 1 cm, "
                        "\N{GREEK SMALL LETTER EPSILON}v 1 cm/s)", "#f3b38c", "-", "D"),
    ("gs", "eps1mm"): ("Genesis, d\N{LATIN SMALL LETTER DOTLESS I}\N{COMBINING CIRCUMFLEX ACCENT} 1 mm, "
                       "\N{GREEK SMALL LETTER EPSILON}v 1 mm/s", "#eb6834", "-", "D"),
    ("gs", "readme"): ("Genesis, d\N{LATIN SMALL LETTER DOTLESS I}\N{COMBINING CIRCUMFLEX ACCENT} 1 mm, "
                       "\N{GREEK SMALL LETTER EPSILON}v 0.1 mm/s", "#a33d0c", "-", "D"),
}


def load():
    rows = []
    for p in sorted(DATA.glob("*.json")):
        if p.name == "summary.json":
            continue
        r = json.loads(p.read_text())
        r["h_ms"] = round(1e3 * r["h"], 6)
        rows.append(r)
    return rows


def herz():
    F, mu = np.array(list(HERZ.values())).T
    c = float(F @ mu / (mu @ mu))                       # F = c mu, through the origin: c = (faces) x (clamping force)
    return {"n": len(F), "holding_N": [float(F.min()), float(F.max())], "mu_static": [float(mu.min()), float(mu.max())],
            "corr_F_mu": float(np.corrcoef(F, mu)[0, 1]), "F_over_mu_fit_N": c,
            "F_over_mu_mean_N": float((F / mu).mean()), "F_over_mu_rel_sd": float((F / mu).std(ddof=1) / (F / mu).mean()),
            "F_rel_sd": float(F.std(ddof=1) / F.mean()), "fit_rel_rms": float(np.sqrt(np.mean((F / (c * mu) - 1) ** 2))),
            "clamp_two_faces_N": c / 2, "source": "Herz and Kyosev 2024, CDATP 5(2):222, Table 2"}


def summary(rows):
    out = {}
    for r in rows:
        key = f"{r['scene']}|{r['engine']}|{r['setting']}"
        e = {k: r.get(k) for k in ("dx", "h_ms", "test", "v", "reading", "resolution", "creep_law", "squeeze_depth",
                                   "squeeze_gap", "upper_pad_x_max", "slipped_out", "out_at", "drag_over_coulomb",
                                   "drag_rms_over_coulomb", "slip_over_travel", "normal_rms_over_N", "failed",
                                   "contact") if k in r}
        if r["scene"] == "wipe" and r["engine"] != "gs" and r.get("trace"):
            # MuJoCo: the plate's bottom under the cloth's top surface (the cloth's mid-surface starts at 0, its
            # contact radius above), over the stroke: through the cloth if more than 2 R
            t, z = np.array(r["trace"]["t"]), np.array(r["trace"]["z"])
            k = t > GR.SETTLE_WIPE + GR.ACCEL_T
            e["plate_depth_m"] = float(C.RAG_RADIUS - (z[k] - GR.PLATE[2] / 2).mean())
        out.setdefault(key, []).append(e)
    for v in out.values():
        v.sort(key=lambda e: (e["dx"], e["h_ms"], str(e.get("test")), e.get("v") or 0))
    return out


def table(rows):
    """The README's table as numbers: per engine and setting, each reading at 5 mm and 1 ms ("at") and its range over
    every mesh and step ("range"): the pads' squeeze (MuJoCo: both faces' depth into the contacts; Genesis: the gap
    each side), the holding force over 2 mu N and its resolution, the creep (mm/s) over 8 s and over 20 s and MuJoCo's
    steady law, the runs whose end moved 30 mm, the wipe's drag over Coulomb's at 1 cm/s, the 10 cm/s wipe's vertical
    force SD over N, the cloth's slip behind the plate."""
    def pick(sel, key, scale=1.0):
        vals = [(r["dx"], r["h_ms"], r[key]) for r in sel if r.get(key) is not None and np.isfinite(r[key])]
        at = [v * scale for dx, h, v in vals if dx == 5 and abs(h - 1) < 1e-9]
        return {"at": at[0] if at else None,
                "range": [min(v for *_, v in vals) * scale, max(v for *_, v in vals) * scale] if vals else None}
    out = {}
    for eng, setting in sorted({(r["engine"], r["setting"]) for r in rows if not r.get("failed")}):
        rs = [r for r in rows if r["engine"] == eng and r["setting"] == setting and not r.get("failed")]
        ramp = [r for r in rs if r["scene"] == "pinch" and r["test"] == "ramp"]
        creep = [r for r in rs if r["scene"] == "pinch" and r["test"] == "creep"]
        creep20 = [r for r in rs if r["scene"] == "pinch" and r["test"] == "creep20"]
        w1 = [r for r in rs if r["scene"] == "wipe" and r["v"] == 0.01]
        w10 = [r for r in rs if r["scene"] == "wipe" and r["v"] == 0.1]
        sq = "squeeze_gap" if eng == "gs" else "squeeze_depth"
        out[f"{eng}|{setting}"] = {
            "squeeze_mm": pick(ramp, sq, 1e3), "hold": pick(ramp, "reading"), "resolution": pick(ramp, "resolution"),
            "creep_8s_mm_s": pick(creep, "reading", 1e3), "creep_20s_mm_s": pick(creep20, "reading", 1e3),
            "creep_law_mm_s": pick(creep + creep20, "creep_law", 1e3),
            "creep_8s_over_law": pick([dict(r, ratio=r["reading"] / r["creep_law"]) for r in creep
                                       if r.get("creep_law") and r.get("reading") is not None], "ratio"),
            "creep_20s_over_law": pick([dict(r, ratio=r["reading"] / r["creep_law"]) for r in creep20
                                        if r.get("creep_law") and r.get("reading") is not None], "ratio"),
            "slipped_out": {"creep": [sum(bool(r["slipped_out"]) for r in creep), len(creep)],
                            "out_at_s": [min((r["out_at"] for r in creep if r["slipped_out"]), default=None),
                                         max((r["out_at"] for r in creep if r["slipped_out"]), default=None)]},
            "wipe_drag_1cm_s": pick(w1, "drag_over_coulomb"), "wipe_drag_10cm_s": pick(w10, "drag_over_coulomb"),
            "wipe_normal_sd_10cm_s": pick(w10, "normal_rms_over_N"), "wipe_normal_sd_1cm_s": pick(w1, "normal_rms_over_N"),
            "wipe_slip_1cm_s": pick(w1, "slip_over_travel"), "wipe_slip_10cm_s": pick(w10, "slip_over_travel"),
            "upper_pad_x_max_m": pick(ramp + creep, "upper_pad_x_max")}
    return out


def main():
    use_house_style()
    rows = load()
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.6))
    for ax in axes:
        style(ax)
        ax.set_xscale("log")
        ax.set_xlabel("h (ms)")
        ax.set_xticks([0.5, 1, 2, 5, 10])
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
    pinch = [r for r in rows if r["scene"] == "pinch" and not r.get("failed")]
    wipe = [r for r in rows if r["scene"] == "wipe" and not r.get("failed")]
    TOPC = 100.0                                      # mm/s: the creep panel's top edge, where runs that slipped out sit
    for (eng, setting), (label, colour, ls, mk) in LINES.items():
        for ax, sel, val in (
                (axes[0], [r for r in pinch if r["test"] == "ramp"], lambda r: r["reading"]),
                (axes[1], [r for r in pinch if r["test"] == "creep"],
                 lambda r: TOPC if r["reading"] is None else 1e3 * r["reading"]),
                (axes[2], [r for r in wipe if r["v"] == 0.1 and r.get("finite")], lambda r: r["normal_rms_over_N"])):
            rs = [r for r in sel if r["engine"] == eng and r["setting"] == setting]
            for dx, faint in ((5, False), (10, True), (2.5, True)):
                pts = sorted((r["h_ms"], val(r)) for r in rs if r["dx"] == dx and val(r) is not None
                             and np.isfinite(val(r)))
                if not pts:
                    continue
                h, y = np.array(pts).T
                if faint:
                    ax.plot(h, y, mk, color=colour, alpha=0.35, ms=4, mec="none", zorder=2)
                else:
                    ax.plot(h, y, ls=ls, marker=mk, color=colour, lw=1.6, ms=5, zorder=3, clip_on=False)
    axes[0].axhline(1.0, color=INK2, lw=0.8, ls=":")
    axes[0].set_ylim(0, 1.1)
    axes[0].set_ylabel("holding force / 2\N{GREEK SMALL LETTER MU}N")
    axes[0].set_title("(a) pinch: pull at 1 mm of slip", fontsize=10)
    axes[1].set_yscale("log")
    axes[1].set_ylim(top=TOPC)
    for setting, eps in (("default", 1e-2), ("eps1mm", 1e-3), ("readme", 1e-4)):
        axes[1].axhline(1e3 * GR.creep_libuipc(eps), color=LINES[("gs", setting)][1], lw=1.0, ls=":", zorder=1)
    for setting in ("d0.999_ir_ell", "t10_ell"):                  # MuJoCo's steady law, at 5 mm
        law = sorted((r["h_ms"], 1e3 * r["creep_law"]) for r in pinch if r["engine"] == "mj" and r["setting"] == setting
                     and r["test"] == "creep" and r["dx"] == 5 and r.get("creep_law"))
        if law:
            axes[1].plot(*np.array(law).T, ls="--", lw=0.9, color=LINES[("mj", setting)][1], zorder=1)
    axes[1].set_ylabel("creep at \N{GREEK SMALL LETTER RHO} = 1/2 (mm/s)")
    axes[1].set_title("(b) pinch: creep at half of 2\N{GREEK SMALL LETTER MU}N (top edge: slipped out)", fontsize=10)
    axes[2].set_yscale("log")
    axes[2].set_ylabel("SD of the plate's vertical force / its weight")
    axes[2].set_title("(c) wipe at 10 cm/s: chatter", fontsize=10)
    handles = [Line2D([], [], ls=ls, marker=mk, color=c, lw=1.6, ms=5, label=lab) for lab, c, ls, mk in LINES.values()]
    axes[2].legend(handles=handles, frameon=False, fontsize=7.8, loc="upper left", bbox_to_anchor=(1.02, 1.02),
                   labelspacing=0.6)
    fig.text(0.5, 0.01, "Strip 10 \N{MULTIPLICATION SIGN} 4 cm, its end 2 cm between two pads, N = 1 N, \N{GREEK SMALL LETTER MU} = 0.9; "
             "wipe: 10 cm cloth under a 6 cm plate of 5 N, \N{GREEK SMALL LETTER MU} 0.9 on the plate, 0.3 on the table.\n"
             "Lines: the 5 mm mesh; faint: 10 and 2.5 mm.  (b): dotted, Genesis's creep law; thin dashed, MuJoCo's law from each 8 s run's last contacts.",
             ha="center", fontsize=8.5, color=INK2)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    clear_legends(fig)
    for e in ("png", "pdf"):
        fig.savefig(C.RESULTS / f"fig_grip.{e}", dpi=200)
    plt.close(fig)
    counts = {}
    for r in rows:
        counts[r["engine"]] = counts.get(r["engine"], 0) + 1
    (DATA / "summary.json").write_text(json.dumps({"herz_kyosev_2024": herz(), "runs_by_engine": counts,
                                                   "table": table(rows), "runs": summary(rows)}, indent=1, default=float))
    print("wrote", C.RESULTS / "fig_grip.png", len(rows), "runs")


if __name__ == "__main__":
    main()

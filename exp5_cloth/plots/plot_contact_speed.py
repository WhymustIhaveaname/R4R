"""Accuracy against cost with contact (runs/contact_speed.py): the lift and the drape, one panel each, one line per
method, as plot_speed_accuracy.py draws the hanging sheet.

Each run is one (method, cells a side, step), renormalized by the pilot's strip, nothing fitted.  x: its wall time
per simulated second (one run at a time on the machine); y: its error.  Lift: the area under the lifted rag, read
every 50 ms over the last 2 s of the hold, against the heavy elastica's, RMS (contact_speed.lift_error).  Drape: the mean of the drape coefficient over the four
placements (SEEDS) against the reference, the finest mesh of README section 2 in the same engine (MuJoCo's for the
three MuJoCo arms, Genesis's for Genesis), both means over placements; a point needs all four placements.  Every run
faint, a method's line its Pareto front; a marker's size the cell, its diameter linear in log dx.  Runs cut (slower
than 1/100 of real time) or failed are not drawn.  Writes results/fig_contact_speed.{png,pdf} and
results/contact_speed/summary.json (the points and the fronts, which the README quotes).

  python plots/plot_contact_speed.py
"""

import glob
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

sys.path[:0] = [str(p) for p in Path(__file__).resolve().parents[1:3]]  # exp5_cloth (its packages), the repository (figures.py)

from theory import common as C  # noqa: E402
from runs.contact_speed import lift_error  # noqa: E402
from figures import INK2, clear_legends, style, use_house_style  # noqa: E402

DATA = C.RESULTS / "contact_speed"
METHODS = {   # name: (label, colour, marker)
    "mj": ("MuJoCo flex, discrete, CPU (float64)", "#1baf7a", "o"),
    "mjw": ("MJWarp flex, discrete (float32), contacts merged (default)", "#2a78d6", "s"),
    "mjw0": ("MJWarp flex, discrete (float32), contacts not merged", "#8a5cd6", "s"),
    "gs": ("Genesis FEM cloth, IPC", "#eb6834", "D"),
}
REFERENCE = {   # the drape's reference in each engine, at rest: MuJoCo's on the timed runs' own model
    # (contact_speed.drape_reference: the frictionless prism, the placement as an initial displacement), Genesis's
    # README section 2's finest mesh at the strip's counterterm (its cylinder frictionless, its placement the same)
    "mujoco": ("contact_speed", "reference_mj_n60_s*.json", "MuJoCo 5 mm, prism, 16 placements"),
    "genesis": ("static_gs", "drape_n60_k0.4378_s*.json", "Genesis 5 mm, 8 placements"),
}
MAX_ERROR = {"lift": (20.0, 12.5, 7.5), "drape": (10.0, 5.0)}   # %: the cheapest runs under these, for the README
STABLE_H = 2.0          # ms: the steps at which MuJoCo's lift (CG, 100 iterations) stays put
FINE_CELLS = {"drape": 36}   # the drape's claims also on these meshes and finer (8.33 mm): on 12.5 and 10 mm the
                             # MuJoCo arms read 15 to 30 % off at 1 and 2 ms, and within 5 % only at some large steps
TOP = 100.0
DRAPE_FLOOR = 1.0       # %: the drape panel's floor; a point below it is drawn on the bottom edge (its own standard
                        # error is in the summary)
SIDE = 1e3 * C.RAG_SIDE


def reference(engine):
    folder, pattern, label = REFERENCE[engine]
    d = np.array([json.loads(Path(p).read_text())["drape"] for p in glob.glob(str(C.RESULTS / folder / pattern))])
    return float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d))), len(d), label


def load():
    rows = [json.loads(p.read_text()) for p in sorted(DATA.glob("*.json"))
            if not p.name.startswith(("check_", "reference_")) and p.name != "summary.json"]
    return [r for r in rows if r.get("method") in METHODS]


def done(r):
    return not r.get("failed") and not r.get("cut") and np.isfinite(r.get("speed", np.nan))


def points(rows, scene):
    """(method, cells, k) -> (x = wall / simulated, y = error in %, dx mm, extra), the drape's over its seeds."""
    out = {}
    if scene == "lift":
        for r in rows:
            if r["scene"] == "lift" and done(r) and np.isfinite(r.get("error", np.nan)):
                err = lift_error(r["area"], r["area_elastica"])     # from the reads (runs before 2026-12-06 22:10
                # UTC kept the mean's error in "error")
                out[(r["method"], r["cells"], r["k"])] = (1 / r["speed"], 100 * err, SIDE / r["cells"],
                                                          {"h_ms": 1e3 * r["h_s"], "swing_pct": 100 * r["swing"],
                                                           "area_over_elastica": r["area_mean_over_elastica"]})
        return out
    refs = {e: reference(e) for e in REFERENCE}
    groups = {}
    for r in rows:
        if r["scene"] == "drape":
            groups.setdefault((r["method"], r["cells"], r["k"]), []).append(r)
    for key, rs in groups.items():
        if len(rs) < 4 or not all(done(r) and np.isfinite(r.get("drape", np.nan)) for r in rs):
            continue
        ref, ref_se = refs["genesis" if key[0] == "gs" else "mujoco"][:2]
        d = np.array([r["drape"] for r in rs])
        se = float(d.std(ddof=1) / np.sqrt(len(d)))
        out[key] = (float(np.mean([1 / r["speed"] for r in rs])), 100 * abs(d.mean() / ref - 1), SIDE / key[1],
                    {"h_ms": 1e3 * rs[0]["h_s"], "drape_mean": float(d.mean()), "drape_se": se, "reference": ref,
                     "error_se_pct": 100 * float(np.hypot(se, ref_se)) / ref})
    return out


def claims(rows, P):
    """The README's sentences as numbers, each by an explicit rule: per scene and method, the cheapest run whose error
    is at most each of MAX_ERROR (over every step, over the steps up to STABLE_H, and for the drape on the meshes of
    FINE_CELLS and finer); the lowest
    error; MJWarp's speed over MuJoCo's on the same mesh and step (all, and up to STABLE_H); the merged and unmerged
    MJWarp's lift areas against each other and against MuJoCo's."""
    out = {}
    for scene in ("lift", "drape"):
        sc = {}
        for name in METHODS:
            pts = [dict(cells=n, h_ms=e["h_ms"], wall_over_sim=x, error_pct=y, **({"error_se_pct": e["error_se_pct"]}
                                                                                     if "error_se_pct" in e else {}))
                   for (m, n, k), (x, y, dx, e) in P[scene].items() if m == name]
            if not pts:
                continue
            c = {"lowest": min(pts, key=lambda p: p["error_pct"])}
            for cap in MAX_ERROR[scene]:
                sels = [("all steps", pts), (f"h <= {STABLE_H:g} ms", [p for p in pts if p["h_ms"] <= STABLE_H + 1e-9])]
                if scene in FINE_CELLS:
                    n0 = FINE_CELLS[scene]
                    sels.append((f"dx <= {SIDE / n0:.3g} mm", [p for p in pts if p["cells"] >= n0]))
                for label, sel in sels:
                    under = [p for p in sel if p["error_pct"] <= cap]
                    c[f"cheapest under {cap:g} %, {label}"] = min(under, key=lambda p: p["wall_over_sim"]) if under else None
            sc[name] = c
        for a, b in (("mj", "mjw"), ("mj", "mjw0"), ("gs", "mjw")):
            A = {(n, e["h_ms"]): x for (m, n, k), (x, y, dx, e) in P[scene].items() if m == a}
            B = {(n, e["h_ms"]): x for (m, n, k), (x, y, dx, e) in P[scene].items() if m == b}
            r = {key: A[key] / B[key] for key in A if key in B}
            stable = {key: v for key, v in r.items() if key[1] <= STABLE_H + 1e-9}
            if r:
                sc[f"{a} over {b}, wall"] = {
                    "all": [min(r.values()), max(r.values())],
                    f"h <= {STABLE_H:g} ms": [min(stable.values()), max(stable.values())] if stable else None,
                    "where_max": [k for k, v in r.items() if v == max(r.values())][0]}
        out[scene] = sc
    lift = {(r["method"], r["cells"], r["k"]): r for r in rows if r["scene"] == "lift" and done(r)}
    for a, b in (("mjw", "mjw0"), ("mj", "mjw")):
        d = {(n, k): abs(lift[(a, n, k)]["area_mean_over_elastica"] / lift[(b, n, k)]["area_mean_over_elastica"] - 1)
             for (m, n, k) in lift if m == a and (b, n, k) in lift}
        stable = {key: v for key, v in d.items() if 1e3 * HS_MS(key[1]) <= STABLE_H + 1e-9}
        out["lift"][f"{a} against {b}, mean area"] = {"all": max(d.values()) if d else None,
                                                      f"h <= {STABLE_H:g} ms": max(stable.values()) if stable else None}
    # the drape, the same placements paired: each seed's coefficient in a over b's, their mean (%) and its standard
    # error over the seeds, by mesh and step
    drape = {(r["method"], r["cells"], r["k"], r["seed"]): r["drape"] for r in rows
             if r["scene"] == "drape" and done(r) and np.isfinite(r.get("drape", np.nan))}
    for a, b in (("mjw0", "mjw"), ("mjw", "mj"), ("mjw0", "mj")):
        pairs = []
        for (m, n, k) in sorted({key[:3] for key in drape if key[0] == a}):
            seeds = [s for (m_, n_, k_, s) in drape if (m_, n_, k_) == (a, n, k) and (b, n, k, s) in drape]
            if len(seeds) < 2:
                continue
            q = np.array([drape[(a, n, k, s)] / drape[(b, n, k, s)] - 1 for s in seeds])
            se = float(q.std(ddof=1) / np.sqrt(len(q)))
            pairs.append(dict(cells=n, h_ms=1e3 * HS_MS(k), seeds=len(q), diff_pct=100 * float(q.mean()),
                              se_pct=100 * se, z=float(q.mean() / se) if se > 0 else None))
        if pairs:
            out["drape"][f"{a} over {b}, coefficient, same placements"] = pairs
    return out


def HS_MS(k):
    from runs.contact_speed import HS
    return HS[k]


def front(pts):
    out = []
    for p in sorted(pts):
        if not out or p[1] < out[-1][1]:
            out.append(p)
    return out


def main():
    use_house_style()
    rows = load()
    machines = {(r.get("node"), r.get("gpu")) for r in rows if done(r)}
    gpus = {r.get("gpu") for r in rows if done(r) and r["method"] != "mj"}
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 6.2))
    summary = {"machines": sorted(map(str, machines)), "gpus": sorted(map(str, gpus))}
    P = {scene: points(rows, scene) for scene in ("lift", "drape")}
    all_dx = sorted({SIDE / r["cells"] for r in rows if done(r)})

    def size(dx):
        fine, coarse = all_dx[0], all_dx[-1]
        return (4 + 9 * np.log(np.asarray(dx) / fine) / np.log(coarse / fine)) ** 2
    for ax, scene in zip(axes, ("lift", "drape")):
        style(ax)
        ax.set_xscale("log")
        ax.set_yscale("log")
        P_ = P[scene]
        summary[scene] = {}
        for name, (label, colour, marker) in METHODS.items():
            pts = [(x, y, dx) for (m, n, k), (x, y, dx, _) in P_.items() if m == name]
            tried = [r for r in rows if r["scene"] == scene and r["method"] == name]
            summary[scene][name] = {
                "points": [dict(cells=n, k=k, wall_over_sim=x, error_pct=y, dx_mm=dx, **extra)
                           for (m, n, k), (x, y, dx, extra) in sorted(P_.items()) if m == name],
                "front": [dict(wall_over_sim=x, error_pct=y, dx_mm=dx) for x, y, dx in front(
                    [p for p in pts if p[1] <= TOP])],
                "tried": len(tried), "cut": sum(bool(r.get("cut")) for r in tried),
                "failed": sum(bool(r.get("failed")) for r in tried)}
            if not pts:
                continue
            x, y, dx = np.array(pts).T
            floor = DRAPE_FLOOR if scene == "drape" else 0.0
            ax.scatter(x, np.clip(y, floor, TOP), s=size(dx), marker=marker, color=colour, alpha=0.3,
                       edgecolors="none", zorder=2, clip_on=False)
            if scene == "drape":                     # the placements' standard error, the reference's with it
                bars = [(px, py, e["error_se_pct"]) for (m, n, k), (px, py, _, e) in P_.items() if m == name]
                bx, by, be = np.array(bars).T
                by = np.maximum(by, DRAPE_FLOOR)
                ax.errorbar(bx, by, yerr=[np.minimum(be, by - 0.99 * DRAPE_FLOOR), be], fmt="none", ecolor=colour,
                            alpha=0.25, elinewidth=1.0, zorder=1)
            kept = front([p for p in pts if p[1] <= TOP])
            if kept:
                fx, fy, fdx = np.array(kept).T
                fy = np.maximum(fy, floor)
                ax.plot(fx, fy, "-", color=colour, lw=2, zorder=3)
                ax.scatter(fx, fy, s=size(fdx), marker=marker, color=colour, edgecolors="white", linewidths=1.0,
                           zorder=4)
        plain = FuncFormatter(lambda v, _: f"{v:g}")
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_formatter(plain)
        ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: f"{v:g}" if f"{v:.0e}"[0] in "25" else ""))
        ax.tick_params(axis="y", which="minor", labelsize=8)
        ax.set_ylim(DRAPE_FLOOR if scene == "drape" else None, TOP)
        ax.set_xlabel("wall time / simulated time")
        ax.set_ylabel("error (%)")
        ax.set_title({"lift": "Lift: area under the lifted rag against the heavy elastica",
                      "drape": "Drape: mean drape coefficient (4 placements) against the finest mesh"}[scene],
                     fontsize=10)
        ax.annotate("better", xy=(0.03, 0.03), xytext=(0.13, 0.13), xycoords="axes fraction",
                    textcoords="axes fraction", ha="left", va="bottom", fontsize=10, color=INK2,
                    arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.5, mutation_scale=14, shrinkA=2, shrinkB=0))
    handles = [Line2D([], [], ls="none", marker=mk, ms=8, color=c, mec="white", mew=1.0, label=lab)
               for lab, c, mk in METHODS.values()]
    axes[1].add_artist(axes[1].legend(
        handles=[Line2D([], [], ls="none", marker="o", ms=float(np.sqrt(size(d))), color="#9a9a9a", mec="none",
                        label=f"{d:.3g} mm") for d in all_dx],
        title="\N{GREEK CAPITAL LETTER DELTA}x", title_fontsize=8.5, frameon=False, loc="lower left",
        bbox_to_anchor=(1.01, -0.02), labelspacing=0.55, prop={"family": "monospace", "size": 8.5}))
    axes[1].legend(handles=handles, frameon=False, fontsize=8.5, loc="upper left", bbox_to_anchor=(1.01, 1.02),
                   labelspacing=0.7)
    summary["claims"] = claims(rows, P)
    refs = {e: reference(e) for e in REFERENCE}
    summary["drape_references"] = {e: dict(mean=m, se=se, n=n, label=lab) for e, (m, se, n, lab) in refs.items()}
    drawn = sum(done(r) for r in rows)
    lines = [f"{' and '.join(sorted(map(str, gpus)))} (GPU runs) and its CPU (MuJoCo), one run at a time.  Line: each "
             f"method's Pareto front.  Faint: every point.",
             f"{drawn} of the {len(rows)} runs finished (the others cut, slower than 1/100 of real time, skipped after a "
             "cut, or failed: MJWarp's 2.5 mm lift, out of host memory).",
             "Steps: lift 20 to 0.5 ms, drape 20 to 1 ms.  Drape: a point below 1 % on the bottom edge; bars, one "
             "standard error of the four placements' mean and of the reference's.",
             "References: " + "; ".join(f"{lab}, {m:.4f} \N{PLUS-MINUS SIGN} {se:.4f}" for m, se, n, lab in refs.values()) + "."]
    fig.text(0.5, 0.01, "\n".join(lines), ha="center", fontsize=8.5, color=INK2, linespacing=1.4)
    fig.tight_layout(rect=(0, 0.10, 1, 1))
    clear_legends(fig)
    for e in ("png", "pdf"):
        fig.savefig(C.RESULTS / f"fig_contact_speed.{e}", dpi=200)
    plt.close(fig)
    DATA.mkdir(exist_ok=True)
    (DATA / "summary.json").write_text(json.dumps(summary, indent=1))
    print("wrote", C.RESULTS / "fig_contact_speed.png")


if __name__ == "__main__":
    main()

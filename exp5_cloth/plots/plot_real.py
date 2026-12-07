"""The real cloths' drape tests against the simulation (runs/real_drape.py, results/real_drape/), and their cantilevers
(runs/real_peirce.py, results/real_cloth/peirce_*.json).  README.zh.md, "真实布料".

Every curve is the mean drape ratio over the placements at each bending length c of the scan, and one interpolator, a
monotone cubic (PCHIP) in ln c through those means, is used for all of it: drawing the curve, reading the c a measured
ratio needs (the root of curve(c) = measured on the rising branch, c at and above the lowest mean: below it a 6 mm mesh
is too coarse for the narrow folds and the ratio rises again), the ratio at the literature's c of the cloth's kind
(the least and the largest of the curve over that range: the ends and the nodes inside it, as a PCHIP is monotone
between nodes) and at another test's c (one fabric at two sizes, or folded and flat).  A ratio under the curve's lowest
mean is reported as that: under this scan's lowest mean, with the placements' range there and the scan's lowest single
placement; the placements' spread is the simulation's, not the photographs' measurement error.

fig_real_drape_hcos: the HCOS rags (folded), small towel and napkins; fig_real_drape_coltraro: Coltraro's four fabrics,
a row each, their A3, A2 folded and A2 tests, each on its measured size.  Genesis (kappa by edge, solid), MuJoCo
(dashed), Genesis on a finer mesh (dash-dot) and with the in-plane shear at SHEAR_LOW (dotted) where run; the band is
the placements' range; the measured ratio a horizontal line, the literature's c of the kind a bar on it.

results/real_cloth/drape_compare.json: the curves, and per cloth and test the measured ratio, the c each engine needs
(and that c's D for a layer), the ratios at the kinds' c, the cross-test readings, the folds at c >= 2 cm.

  python plots/plot_real.py           # the figures, the json and README.zh.md's tables (raises if a run is missing)
  python plots/plot_real.py partial   # the same with the runs there are, for a look while they run
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq

sys.path[:0] = [str(p) for p in Path(__file__).resolve().parents[1:3]]  # exp5_cloth (its packages), the repository (figures.py)

from theory import common as C  # noqa: E402
from theory import real_cloth as RC  # noqa: E402
from runs import real_drape as RD  # noqa: E402
from figures import INK, INK2, style, use_house_style  # noqa: E402

GS, MJ, SHEAR = "#2a78d6", "#eb6834", "#1baf7a"      # house colours (figures.py), validated together (dataviz)
OUT = C.RESULTS / "real_cloth"
NAMES = {"towel_rag": "HCOS 毛巾抹布", "linen_rag": "HCOS 亚麻抹布", "checkered_rag": "HCOS 格子抹布",
         "waffle_rag": "HCOS 华夫格抹布", "small_towel": "HCOS 小毛巾", "cotton_napkin": "HCOS 棉餐巾",
         "linen_napkin": "HCOS 亚麻餐巾", "polyester": "聚酯", "wool": "羊毛", "stiff_cotton": "硬棉布", "denim": "牛仔布"}
TEST_NAMES = {"a3": "A3", "a2_folded": "A2 对折", "a2": "A2"}
KIND_NAMES = {"plain cotton": "平纹棉", "terry (Krasteva)": "毛巾布 (Krasteva)", "terry (Mutlu Ala)": "毛巾布 (Mutlu Ala)",
              "wool blend": "羊毛混纺"}


def variant(r):
    """The run's variant of its geometry's scan: "" (the scan), "dx3" (a finer mesh), "G20", "Y5000", "rho0.5", "mu0.6"."""
    default = RD.cells(r["geom"])[3]
    return (("" if abs(r["dx"] - default) < 1e-9 else f"dx{1e3 * r['dx']:.4g}")
            + ("" if r["rho_a"] == RD.RHO_A else f"rho{r['rho_a']:g}") + ("" if r["Y"] == RD.Y_REF else f"Y{r['Y']:g}")
            + ("" if r["mu"] == 0 else f"mu{r['mu']:g}") + ("" if r.get("shear") is None else f"G{r['shear']:g}"))


def load(partial=False):
    """{(engine, geom, variant): {c: [run, ...]}} of the runs in runs/real_drape.plan() (all of them unless partial)."""
    names = {RD.name_of(e, r) for e in ("genesis", "mujoco") for r in RD.plan(e)}
    if not partial:
        missing = {e: RD.missing(e) for e in ("genesis", "mujoco")}
        if any(missing.values()):
            raise SystemExit(f"runs missing: { {e: len(m) for e, m in missing.items()} } (runs/real_drape.py missing)")
    out = defaultdict(lambda: defaultdict(list))
    for p in sorted(RD.OUT.glob("*.json")):
        if p.stem not in names:
            continue
        r = json.loads(p.read_text())
        if r["engine"] == "mujoco":
            assert r.get("init") == "flat rest, placement in the start", f"{p.name}: an old MuJoCo placement"
        out[(r["engine"], r["geom"], variant(r))][r["c"]].append(r)
    return out


class Curve:
    """The mean drape ratio over the placements at each c, and its one interpolator (PCHIP in ln c)."""

    def __init__(self, runs):
        self.c = np.array(sorted(c for c, v in runs.items() if len(v) >= 2))
        ratios = [np.array([r["drape"] for r in runs[c]]) for c in self.c]
        self.mean = np.array([x.mean() for x in ratios])
        self.lo = np.array([x.min() for x in ratios])
        self.hi = np.array([x.max() for x in ratios])
        self.n = np.array([len(x) for x in ratios])
        self.folds = {float(c): sorted(r["folds"] for r in runs[c]) for c in self.c}
        self.f = PchipInterpolator(np.log(self.c), self.mean) if len(self.c) > 1 else None

    def __call__(self, c):
        """The curve at c, or None off the scan."""
        if self.f is None or not self.c[0] * (1 - 1e-12) <= c <= self.c[-1] * (1 + 1e-12):
            return None
        return float(self.f(np.log(c)))

    def root(self, target):
        """(c, "") with curve(c) = target on the rising branch; (None, "below") under the lowest mean; (c_max, ">")
        over the branch's highest."""
        k = int(np.argmin(self.mean))
        if target < self.mean[k]:
            return None, "below"
        if target > self.mean[k:].max():
            return float(self.c[-1]), ">"
        for i in range(k, len(self.c) - 1):
            a, b = self.mean[i] - target, self.mean[i + 1] - target
            if a == 0:
                return float(self.c[i]), ""
            if a * b <= 0:
                lc = brentq(lambda x: float(self.f(x)) - target, np.log(self.c[i]), np.log(self.c[i + 1]),
                            xtol=1e-12)
                return float(np.exp(lc)), ""
        return float(self.c[-1]), ""

    def over(self, lo, hi):
        """(least, largest) of the curve over [lo, hi], the ends and the nodes inside; None at an end off the scan."""
        ends = [self(lo), self(hi)]
        if None in ends:
            return tuple(ends)
        vals = ends + [float(m) for c, m in zip(self.c, self.mean) if lo < c < hi]
        return min(vals), max(vals)

    def summary(self):
        return {f"{c:g}": dict(mean=float(m), lo=float(a), hi=float(b), n=int(k), folds=self.folds[float(c)])
                for c, m, a, b, k in zip(self.c, self.mean, self.lo, self.hi, self.n)}


def tests():
    """Every measured drape ratio: (cloth, test, geometry, ratio, rho_A of a layer, layers)."""
    out = []
    for name, f in RC.HCOS.items():
        a, b = f["size"]
        out.append((name, f["geom"], f["geom"], f["drape"] / 100, f["mass"] / (a * b), f["layers"]))
    for name, f in RC.COLTRARO.items():
        for test, (d, sa, sb, p) in f["tests"].items():
            out.append((name, test, RC.geom_of(sa, sb, p), d / 100, f["rho_a"], 2 if test == "a2_folded" else 1))
    return out


FINE = {"a3": "dx3", "hcos_towel": "dx3.125"}       # Genesis's finer meshes (runs/real_drape.DX_FINE)


def curves(data):
    """{(engine label, geom): Curve}: "genesis", "mujoco", "genesis_fine" (3 or 3.125 mm), "genesis_G20"."""
    out = {}
    for (engine, geom, var), runs in data.items():
        label = {"": engine, f"G{RD.SHEAR_LOW:g}": "genesis_G20"}.get(var)
        if var == FINE.get(geom) and engine == "genesis":
            label = "genesis_fine"
        if label:
            out[(label, geom)] = Curve(runs)
    return out


def compare(cv):
    cls = RC.class_c()
    rows = []
    for name, test, geom, measured, rho, layers in tests():
        row = dict(cloth=name, test=test, geom=geom, measured=measured, rho_a=rho, layers=layers,
                   kinds=list(RC.CLASS[name]))
        for label in ("genesis", "mujoco", "genesis_fine"):
            cu = cv.get((label, geom))
            if cu is None or cu.f is None:
                continue
            c, bound = cu.root(measured)
            k = int(np.argmin(cu.mean))
            e = dict(c=c, bound=bound, D_layer=None if c is None else rho * C.G * c ** 3,
                     check=None if c is None or bound else cu(c),
                     lowest_mean=float(cu.mean[k]), c_lowest=float(cu.c[k]),
                     lowest_range=(float(cu.lo[k]), float(cu.hi[k])), lowest_placement=float(cu.lo.min()),
                     c_lowest_placement=float(cu.c[np.argmin(cu.lo)]))
            e["at_kind"] = {kind: cu.over(*cls[kind]) for kind in RC.CLASS[name]}
            row[label] = e
        rows.append(row)
    # one fabric, two tests: the ratio of one test's curve at the c the other test needs
    for row in rows:
        if row["cloth"] not in RC.COLTRARO or row["test"] == "a3":
            continue
        a3 = next(r for r in rows if r["cloth"] == row["cloth"] and r["test"] == "a3")
        for label in ("genesis", "mujoco"):
            if label in a3 and label in row and a3[label]["c"] is not None and not a3[label]["bound"]:
                row[label]["at_a3_c"] = cv[(label, row["geom"])](a3[label]["c"])
    return rows


def folds_at_large_c(cv):
    """The folds of every placement at c >= 2 cm, by engine and geometry (the 6 mm scans)."""
    out = {}
    for (label, geom), cu in cv.items():
        if label in ("genesis", "mujoco"):
            out[f"{label}/{geom}"] = {f"{c:g}": f for c, f in cu.folds.items() if c >= 0.02 - 1e-12}
    return out


def draw(ax, cv, geom, measured):
    """One panel: the curves of geom, and the measured lines [(name, ratio, kinds)]."""
    cls = RC.class_c()
    for label, color, ls, marker, text in (("genesis", GS, "-", "o", "Genesis, κ by edge"),
                                           ("mujoco", MJ, "--", "o", "MuJoCo"),
                                           ("genesis_fine", GS, "-.", "^", "Genesis, finer mesh (3 or 3.125 mm)"),
                                           ("genesis_G20", SHEAR, ":", "s", f"Genesis, shear {RD.SHEAR_LOW:g} N/m")):
        cu = cv.get((label, geom))
        if cu is None or cu.f is None:
            continue
        x = np.exp(np.linspace(np.log(cu.c[0]), np.log(cu.c[-1]), 100))
        ax.plot(x * 100, 100 * cu.f(np.log(x)), ls, color=color, lw=2, label=text)
        ax.plot(cu.c * 100, cu.mean * 100, marker, color=color, ms=4, ls="none")
        if label in ("genesis", "mujoco"):
            ax.fill_between(cu.c * 100, cu.lo * 100, cu.hi * 100, color=color, alpha=0.12, lw=0)
    for k, (name, y, kinds) in enumerate(sorted(measured, key=lambda m: m[1])):
        ax.axhline(y * 100, color=INK2, lw=0.8)
        ax.text(0.98 if k % 2 == 0 else 0.02, y * 100, name, transform=ax.get_yaxis_transform(),
                ha="right" if k % 2 == 0 else "left", va="bottom", fontsize=7.5, color=INK)
        for j, kind in enumerate(kinds):
            lo, hi = cls[kind]
            ax.plot([lo * 100, hi * 100], [y * 100] * 2, color=INK, lw=4 - 1.5 * j, solid_capstyle="butt", alpha=0.55)
    ax.set_xscale("log")
    ax.set_xlim(0.65, 4.3)
    ax.set_xticks([0.7, 1, 1.4, 2, 2.8, 4])
    ax.set_xticklabels(["0.7", "1", "1.4", "2", "2.8", "4"])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("bending length c (cm)")
    ax.set_ylabel("drape ratio (%)")
    style(ax)


NOTE = ("6 mm meshes (6.0 to 6.5 mm) unless marked; recipe.py's drape stiffness\n"
        "lines: measured drape ratios, one photograph each\n"
        "bars on a line: the bending lengths the literature gives that kind\n"
        "  (the small towel: Krasteva's terry, thick; Mutlu Ala's, thin)\n"
        "bands: the placements' range (4 or 6 placements)\n"
        "a folded cloth: one sheet of two layers' mass and bending\n  (layers free to slide)")


def figures(cv, rows):
    use_house_style()
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.4))
    for ax, geom, title in zip(axes, ("hcos_rag", "hcos_towel", "hcos_napkin"),
                               ("HCOS rags, folded: 35 x 50 cm on 21 cm", "HCOS small towel: 30 x 50 cm on 18 cm",
                                "HCOS napkins: 50 x 50 cm on 30 cm")):
        draw(ax, cv, geom, [(r["cloth"].replace("_", " "), r["measured"], r["kinds"]) for r in rows
                            if r["geom"] == geom and r["cloth"] in RC.HCOS])
        ax.set_title(title, fontsize=10)
    handles = {t: h for a in axes[:3] for h, t in zip(*a.get_legend_handles_labels())}
    axes[3].axis("off")
    axes[3].legend(handles.values(), handles.keys(), loc="upper left", fontsize=9, frameon=False)
    axes[3].text(0.0, 0.62, NOTE, transform=axes[3].transAxes, va="top", fontsize=8.5, color=INK)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(C.RESULTS / f"fig_real_drape_hcos.{ext}", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(4, 3, figsize=(13.5, 15))
    for i, name in enumerate(RC.COLTRARO):
        for j, test in enumerate(("a3", "a2_folded", "a2")):
            r = next(r for r in rows if r["cloth"] == name and r["test"] == test)
            sa, sb, p = RC.COLTRARO[name]["tests"][test][1:]
            draw(axes[i, j], cv, r["geom"], [(f"{name.replace('_', ' ')}, measured", r["measured"], r["kinds"])])
            axes[i, j].set_title(f"{name.replace('_', ' ')}, {test.replace('_', ' ')}: {sa} x {sb} cm on {p} cm"
                                 + (" (two layers)" if test == "a2_folded" else ""), fontsize=10)
    handles = {t: h for a in axes.ravel() for h, t in zip(*a.get_legend_handles_labels())}
    fig.legend(handles.values(), handles.keys(), loc="lower center", ncol=4, fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(C.RESULTS / f"fig_real_drape_coltraro.{ext}", dpi=150)
    plt.close(fig)


def tables(rows):
    """README.zh.md's table: per test, the c each engine needs (and its D a layer), and the ratio at the kinds' c."""
    print("| 布 | 测试 | 实测 | 要的 $c$: Genesis | MuJoCo | Genesis 细网格 | 同类 $c$ 下: Genesis | MuJoCo | Genesis 细网格 |")
    print("|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        def cstr(e):
            if e not in r:
                return "-"
            v = r[e]
            if v["bound"] == "below":
                return (f"低于最低均值 {100 * v['lowest_mean']:.2f}% (摆放 {100 * v['lowest_range'][0]:.1f} 到 "
                        f"{100 * v['lowest_range'][1]:.1f}%)")
            if v["bound"] == ">":
                return f"> {100 * v['c']:.1f} cm"
            return f"{100 * v['c']:.2f} cm ({1e6 * v['D_layer']:.3g} µN·m)"

        def kind_str(e):
            if e not in r or not r[e]["at_kind"]:
                return "-"
            return "; ".join(f"{KIND_NAMES[k]} " + " 到 ".join("-" if x is None else f"{100 * x:.1f}%" for x in v)
                             for k, v in r[e]["at_kind"].items())
        test = TEST_NAMES.get(r["test"]) or "对折" if r["layers"] == 2 and r["cloth"] in RC.HCOS else \
            TEST_NAMES.get(r["test"], "平铺")
        a, b, p = RD.GEOMS[r["geom"]][:3]
        print(f"| {NAMES[r['cloth']]} | {test}, {100 * a:g}×{100 * b:g} / {100 * p:g} | {100 * r['measured']:.1f}% | "
              f"{cstr('genesis')} | {cstr('mujoco')} | {cstr('genesis_fine')} | {kind_str('genesis')} | "
              f"{kind_str('mujoco')} | {kind_str('genesis_fine')} |")


def peirce():
    """README.zh.md's cantilever table, from results/real_cloth/peirce_*.json."""
    out = {}
    for engine in ("genesis", "mujoco"):
        p = OUT / f"peirce_{engine}.json"
        if p.exists():
            out[engine] = json.loads(p.read_text())
    cant = RC.cantilever()
    print("| 布 | $\\rho_A$ g/m² | $c$ 经 / 纬, mm | 各向同性 $c$, mm | $c_\\text{sim}/c$: Genesis, 5 / 2.5 mm | "
          "MuJoCo, 5 / 2.5 mm |")
    print("|---|---|---|---|---|---|")
    for name, v in cant.items():
        cells = []
        for engine in ("genesis", "mujoco"):
            rs = [r for r in out.get(engine, []) if r["fabric"] == name]
            cells.append(" / ".join(f"{r['c_sim_over_c']:.4f}" for r in rs) or "-")
        cw = (f"{1e3 * v['c']:.1f} (一个值)" if v["one_value"]
              else f"{1e3 * v['c_warp']:.1f} / {1e3 * v['c_weft']:.1f}")
        print(f"| {fabric_label(name)} | {1e3 * v['rho_a']:.0f} | {cw} | {1e3 * v['c']:.1f} | {cells[0]} | {cells[1]} |")
    widths = {e: [r["dx"] * RD_ACROSS() for r in rs] for e, rs in out.items()}
    print("strip widths (mm):", {e: (round(1e3 * min(w), 1), round(1e3 * max(w), 1)) for e, w in widths.items()})


def fabric_label(name):
    """The cantilever fabric's name in README.zh.md's tables (theory/real_cloth.py's CANTILEVER keys)."""
    kind, _, tag = name.partition("_")
    if name.startswith("terry_mutlu_"):
        return f"毛巾布 {name.rsplit('_', 1)[1]} (Mutlu Ala, 未洗)"
    if name == "cotton_szymanska":
        return "平纹棉"
    return {"terry": "毛巾布", "wool": "羊毛混纺"}[kind] + " " + tag


def RD_ACROSS():
    from runs.real_peirce import ACROSS
    return ACROSS


def notes(cv, rows):
    """The numbers README 5 and NOTES quote, on stdout: the curves, the cross-test readings, the folds at c >= 2 cm."""
    for (label, geom), cu in sorted(cv.items()):
        print(f"{label:13s} {geom:12s}", " ".join(f"{100 * c:.1f}:{100 * m:.1f}[{100 * a:.1f},{100 * b:.1f}]"
                                                 for c, m, a, b in zip(cu.c, cu.mean, cu.lo, cu.hi)))
    for r in rows:
        if r["cloth"] in RC.COLTRARO:
            print(r["cloth"], r["test"], {lab: (None if r[lab]["c"] is None else round(100 * r[lab]["c"], 2),
                                                r[lab]["bound"], r[lab].get("at_a3_c")) for lab in
                                          ("genesis", "mujoco", "genesis_fine") if lab in r})
    for k, v in folds_at_large_c(cv).items():
        print("folds", k, v)


if __name__ == "__main__":
    partial = len(sys.argv) > 1 and sys.argv[1] == "partial"
    data = load(partial)
    cv = curves(data)
    rows = compare(cv)
    OUT.mkdir(parents=True, exist_ok=True)
    checks = {f"{e}/{g}/{v}": {f"{c:g}": [r["drape"] for r in rs] for c, rs in sorted(d.items())}
              for (e, g, v), d in data.items() if v and not v.startswith("dx")}
    if not partial:
        (OUT / "drape_compare.json").write_text(json.dumps(dict(
            curves={f"{lab}/{g}": cu.summary() for (lab, g), cu in cv.items()}, checks=checks, cloths=rows,
            folds_at_large_c=folds_at_large_c(cv), kes_secant=RC.kes_secant(),
            runs={e: len(RD.plan(e)) for e in ("genesis", "mujoco")}), indent=1, default=float))
    figures(cv, rows)
    tables(rows)
    print()
    peirce()
    notes(cv, rows)

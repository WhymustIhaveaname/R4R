"""Real cloths: what was measured on them, where, and the simulation parameters derived from it (README.zh.md,
"真实布料"; NOTES.md, findings of 2026-12-07).  The numbers are copied from the sources named beside them; the conversions are
done here.  No measured file is copied into the repository.

  python theory/real_cloth.py     # results/real_cloth/params.json, and the README's tables on stdout

Units: rho_A in kg/m^2, D (bending rigidity per width) in N m, Y (membrane stiffness, force per width over strain) and
G (in-plane shear stiffness) in N/m, the bending length c = (D / rho_A g)^(1/3) in m.
Conversions: 1 gf cm^2/cm (KES B) = 9.807e-5 N m; 1 mg cm (G = W c^3, W in mg/cm^2, c in cm) = 9.807e-8 N m;
KES shear 1 gf/(cm deg) = 56.19 N/m; KES EMT is the strain at 500 gf/cm = 490.3 N/m.
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))          # exp5_cloth, for its packages

from theory import common as C  # noqa: E402

G = C.G
KES_B = 9.80665e-5          # N m per gf cm^2/cm
KES_F = 490.3               # N/m: KES-FB1's 500 gf/cm
KES_G = 0.980665 * 180 / np.pi   # N/m per gf/(cm deg)
F_PULL = 0.5 * G            # N: Garcia-Camacho's luggage scale at 0.5 kg (assumed for the HCOS numbers)

# ---- the Household Cloth Object Set ----------------------------------------------------------------------------
# Garcia-Camacho, Borras, Calli, Norton, Alenya, RA-L 7(3):5866 (2022), Table II (p. 3), the same in Garcia-Camacho's
# thesis (UPC 2025, Table 4.1, p. 56): size, mass, and "% of elasticity under tension" in the columns Length, Width,
# Diagonal, in that order (the elongation along the long edge, the short edge and the diagonal).  The load is not
# given: the 0.5 kg of the later protocol (Garcia-Camacho et al. 2024; the thesis, section 5.2) is not stated to apply
# to these numbers, so their membrane is an estimate at an assumed 0.5 kg (HCOS_LOAD_ASSUMED).
# drape: the stiffness (%) of TextileCharacterization_repo/code/results/HCOS/HCOS_stiffness_data.csv, measured on the
# cloth folded to (short, long) on a plate of 60 % of the short edge (the csv's columns), one photograph each.
HCOS_LOAD_ASSUMED = True
HCOS = {
    "towel_rag": dict(size=(0.5, 0.7), mass=0.05, elongation_lwd=(4, 4, 17), drape=21.4, geom="hcos_rag", layers=2),
    "linen_rag": dict(size=(0.5, 0.7), mass=0.05, elongation_lwd=(1, 2, 10), drape=16.2, geom="hcos_rag", layers=2),
    "checkered_rag": dict(size=(0.5, 0.7), mass=0.08, elongation_lwd=(4, 7, 17), drape=15.5, geom="hcos_rag",
                          layers=2),
    "waffle_rag": dict(size=(0.5, 0.7), mass=0.10, elongation_lwd=(4, 4, 23), drape=21.8, geom="hcos_rag", layers=2),
    "small_towel": dict(size=(0.3, 0.5), mass=0.080, elongation_lwd=(5, 4, 17), drape=20.4, geom="hcos_towel",
                        layers=1),
    "cotton_napkin": dict(size=(0.5, 0.5), mass=0.05, elongation_lwd=(2, 1, 13), drape=4.0, geom="hcos_napkin",
                          layers=1),
    "linen_napkin": dict(size=(0.5, 0.5), mass=0.05, elongation_lwd=(2, 2, 16), drape=9.2, geom="hcos_napkin",
                         layers=1),
}

# ---- Coltraro, Borras, Alberich-Carraminana, Torras, IJRR 44(9):1431 (2025), Fig. 1's table (p. 3) ---------------
# rho_A (kg/m^2), friction (inclined plane on printing paper, static), elongation (%) along the short and long edges and
# the diagonal at 0.5 kg ("Elasticity given for the short, long edges and the diagonal, respectively"; which piece, A3
# or A2, is not said).  drape (%): TextileCharacterization_repo/code/results/Franco/Franco_stiffness_data.csv, each test
# with its own measured short and long sides (cm) and plate (cm): A3 (the table's numbers), A2 folded once, A2.
# The table gives stiff cotton and denim the same density, 0.3046, to the last digit.
COLTRARO = {
    "polyester": dict(rho_a=0.1042, friction=0.48, elongation_sld=(3.3, 3.5, 11.3),
                      tests=dict(a3=(7.6, 30, 43, 18), a2_folded=(11.1, 30, 43, 18), a2=(4.3, 43, 60, 25))),
    "wool": dict(rho_a=0.1804, friction=0.59, elongation_sld=(5.0, 2.4, 9.6),
                 tests=dict(a3=(12.9, 30, 42, 18), a2_folded=(15.8, 30, 43, 18), a2=(5.8, 43, 59, 25))),
    "stiff_cotton": dict(rho_a=0.3046, friction=0.68, elongation_sld=(0.8, 0.6, 1.0),
                         tests=dict(a3=(43.7, 30, 42, 18), a2_folded=(49.0, 28, 42, 18), a2=(24.4, 42, 56, 25))),
    "denim": dict(rho_a=0.3046, friction=0.8, elongation_sld=(10.0, 3.8, 11.3),
                  tests=dict(a3=(20.3, 30, 40, 18), a2_folded=(20.1, 31, 42, 18), a2=(8.0, 42, 62, 25))),
}
COLTRARO_SIZE = dict(a3=(0.297, 0.420), a2=(0.42, 0.594))     # the nominal sizes, for the pull test


def geom_of(short_cm, long_cm, plate_cm):
    """runs/real_drape.GEOMS's name for a drape test's measured size."""
    if (short_cm, long_cm, plate_cm) == (30, 42, 18):
        return "a3"
    return f"c{short_cm}x{long_cm}"


# ---- fabrics with a cantilever (Peirce, ASTM D1388 / BS 3356 at 41.5 deg) bending measurement -----------------------
# rho_A (kg/m^2), D warp and weft (N m), D = rho_A g c^3 with c the bending length (half the overhang).
CANTILEVER = {
    # Krasteva, JTATM 9(3) (2015): woven terry, fibre not stated; Table 2 (mass), Table 5 (cantilever, uN m), p. 6
    **{f"terry_F{i + 1}": dict(rho_a=w * 1e-3, D=(dw * 1e-6, df * 1e-6), kind="terry (Krasteva)",
                               source="Krasteva 2015")
       for i, (w, dw, df) in enumerate([(353.28, 6.87, 7.18), (458.15, 20.42, 14.06), (318.15, 6.91, 7.11),
                                        (361.45, 7.85, 7.68), (506.75, 20.24, 13.92), (626.00, 18.72, 11.64),
                                        (503.43, 15.05, 7.45), (455.88, 25.27, 11.39), (385.28, 28.84, 12.13)])},
    # Ancutiene, Materials Science (Medziagotyra) 16(4) (2010): wool blend outer fabrics, broken twill; Table 1
    # (W), Table 2 (B_FAST, the cantilever of FAST, BS 3356, c = l/2, 1e-6 N m)
    "wool_ST8": dict(rho_a=0.251, D=(25.00e-6, 18.58e-6), kind="wool blend", source="Ancutiene 2010"),
    "wool_ST10": dict(rho_a=0.244, D=(17.11e-6, 11.19e-6), kind="wool blend", source="Ancutiene 2010"),
    "wool_SM": dict(rho_a=0.211, D=(10.60e-6, 7.62e-6), kind="wool blend", source="Ancutiene 2010"),
    "wool_R": dict(rho_a=0.398, D=(55.64e-6, 32.20e-6), kind="wool blend", source="Ancutiene 2010"),
    # Szymanska, IJMS (2025), section 4.2 (145 g/m^2, plain, bleached) and Table 3 (bending length 15 mm, one value
    # for both directions); its flexural rigidity, 7 uJ/m, is G = 1.421e-5 W c^3 with W in g/m^2, c in mm and G in
    # uJ/m (= uN m): ASTM D1388-08's coefficient, 45 % above Peirce's 9.807e-6 in the same units (Lammens 2014)
    "cotton_szymanska": dict(rho_a=0.145, c=0.015, kind="plain cotton", source="Szymanska 2025", one_value=True),
    # Mutlu Ala, Tekstil ve Konfeksiyon 27(4) (2017): woven terry, 100 % cotton, unwashed; Table 1 (Mp, g/m^2), Table 6
    # ("general bending rigidity", mg cm, TS 1409, a constant-angle tester: one value for both directions, the
    # overall G = W c^3 with W in mg/cm^2)
    **{f"terry_mutlu_{i + 1}": dict(rho_a=w * 1e-3, D=(g * 9.80665e-8,) * 2, kind="terry (Mutlu Ala)",
                                    source="Mutlu Ala 2017", one_value=True)
       for i, (w, g) in enumerate([(449, 29.47), (445, 25.73), (468, 24.56), (458, 26.59), (471, 25.09), (448, 22.31),
                                   (431, 23.62), (446, 22.30), (432, 19.42)])},
}
# KES-FB bending (B per width, gf cm^2/cm) of plain cotton, with the tensile EMT (%) at 500 gf/cm and the shear G
KES = {
    # Kan, Materials (2013): semi-bleached plain cotton 175 g/m^2, control, Table 4 (no direction given)
    "cotton_kan": dict(rho_a=0.175, B=(0.103, 0.103), EMT=(9.14, 9.14), G_kes=(2.81, 2.81), source="Kan 2013",
                       one_value=True),
    # Utkun, Industria Textila 72(6) (2021): S1, plain cotton 80/2 Ne, 69.1 g/m^2; Tables 3, 5, 7, 9 (warp, weft)
    "cotton_utkun": dict(rho_a=0.0691, B=(0.024, 0.022), EMT=(5.867, 6.001), G_kes=(0.402, 0.237), source="Utkun 2021"),
    # Ramaiah (fibre2fashion): Table 3, C plain shirting and D plain suiting; W in mg/cm^2, no EMT printed
    "cotton_ramaiah_C": dict(rho_a=0.1252, B=(0.0270, 0.0270), EMT=None, G_kes=(0.52, 0.52), source="Ramaiah",
                             one_value=True),
    "cotton_ramaiah_D": dict(rho_a=0.2460, B=(0.1249, 0.1249), EMT=None, G_kes=(1.58, 1.58), source="Ramaiah",
                             one_value=True),
}

# ---- friction of cloth on hard flat surfaces --------------------------------------------------------------------
FRICTION = [
    # (cloth, surface, mu, static or kinetic, source)
    ("cotton twill 208 g/m^2", "glass", 0.27, "kinetic", "Truncyte 2006, Table 2"),
    ("cotton twill 208 g/m^2", "PMMA", 0.21, "kinetic", "Truncyte 2006, Table 2"),
    ("linen plain 210 g/m^2", "glass", 0.31, "kinetic", "Truncyte 2006, Table 2"),
    ("linen plain 210 g/m^2", "PMMA", 0.15, "kinetic", "Truncyte 2006, Table 2"),
    ("towel 0.30 kg/m^2", "melamine-faced chipboard", 0.28, "static", "Petrik 2016, Table III"),
    ("towel 0.60 kg/m^2", "melamine-faced chipboard", 0.24, "static", "Petrik 2016, Table III"),
    ("denim 0.70 kg/m^2", "melamine-faced chipboard", 0.26, "static", "Petrik 2016, Table III"),
    ("polyester (Coltraro)", "printing paper", 0.48, "static, incline", "Coltraro 2025, Fig. 1"),
    ("wool (Coltraro)", "printing paper", 0.59, "static, incline", "Coltraro 2025, Fig. 1"),
    ("stiff cotton (Coltraro)", "printing paper", 0.68, "static, incline", "Coltraro 2025, Fig. 1"),
    ("denim (Coltraro)", "printing paper", 0.8, "static, incline", "Coltraro 2025, Fig. 1"),
]


def c_of(D, rho_a):
    return (D / (rho_a * G)) ** (1 / 3)


def cantilever():
    """Each cantilever fabric: rho_A, D warp and weft, their bending lengths, and the isotropic cloth's D = sqrt(D_warp
    D_weft) (BS 3356's overall rigidity) and c."""
    out = {}
    for name, f in CANTILEVER.items():
        if "c" in f:
            D = f["rho_a"] * G * f["c"] ** 3
            Dw = Df = D
        else:
            Dw, Df = f["D"]
        D = np.sqrt(Dw * Df)
        out[name] = dict(kind=f["kind"], source=f["source"], rho_a=f["rho_a"], D_warp=Dw, D_weft=Df, D=D,
                         c_warp=c_of(Dw, f["rho_a"]), c_weft=c_of(Df, f["rho_a"]), c=c_of(D, f["rho_a"]),
                         one_value=f.get("one_value", False))
    return out


def cantilever_c():
    """{fabric: the isotropic cloth's bending length}, for runs/real_peirce.py."""
    return {k: v["c"] for k, v in cantilever().items()}


def kes():
    out = {}
    for name, f in KES.items():
        Dw, Df = (b * KES_B for b in f["B"])
        D = np.sqrt(Dw * Df)
        r = dict(source=f["source"], rho_a=f["rho_a"], D_warp=Dw, D_weft=Df, D=D, c=c_of(D, f["rho_a"]),
                 G_kes=[g * KES_G for g in f["G_kes"]], one_value=f.get("one_value", False))
        if f["EMT"]:
            r["Y_secant_490"] = [KES_F / (e / 100) for e in f["EMT"]]
        out[name] = r
    return out


def class_c():
    """The bending lengths the literature gives a kind of cloth (isotropic, sqrt of warp and weft or the one value),
    min and max, from fabrics with a measured density: plain cotton (cantilever and KES), terry (Krasteva's and Mutlu
    Ala's apart: they disagree), wool blends."""
    cant, k = cantilever(), kes()
    cotton = [v["c"] for v in cant.values() if v["kind"] == "plain cotton"] + [v["c"] for v in k.values()]
    out = {"plain cotton": (min(cotton), max(cotton))}
    for kind in ("terry (Krasteva)", "terry (Mutlu Ala)", "wool blend"):
        cs = [v["c"] for v in cant.values() if v["kind"] == kind]
        out[kind] = (min(cs), max(cs))
    return out


def kes_secant():
    """KES EMT's secant at 490 N/m: the distinct values (N/m), min and max."""
    vals = sorted({round(y, 1) for v in kes().values() for y in v.get("Y_secant_490", [])})
    return dict(values=vals, min=vals[0], max=vals[-1])


# which kinds of the literature each tested cloth is compared with, if any: by its name and density (the HCOS gives no
# fibre).  The cotton napkin is a plain weave in its micrograph (project_page/unpacked/Microscopic_imgs), the small
# towel's 533 g/m^2 is a terry's (Krasteva's 318 to 626, Mutlu Ala's 431 to 471); the towel, waffle and checkered rags'
# fibre is not given (the towel rag's micrograph shows a plain weave, no loops); linen, denim, polyester: no bending
# with a density in these sources (Wang 2011's denim and polyesters have a density and a bending stiffness, but a
# coefficient of Bridson's discrete hinge, piecewise in curvature (alpha = 0, 5, ..., 20 1/m: its Fig. 6, ARCSim's
# dde.cpp), whose continuum limit depends on the topology of the mesh it was fitted on: not converted; NOTES);
# Coltraro's stiff cotton taken as plain cotton, its wool (180 g/m^2) as the wool blends (211 to 398 g/m^2)
CLASS = {"towel_rag": (), "linen_rag": (), "checkered_rag": (), "waffle_rag": (),
         "small_towel": ("terry (Krasteva)", "terry (Mutlu Ala)"), "cotton_napkin": ("plain cotton",),
         "linen_napkin": (), "polyester": (), "wool": ("wool blend",), "stiff_cotton": ("plain cotton",), "denim": ()}


def pull(size, eps_sld):
    """The membrane the elongations under F_PULL mean (theory/pull_test.py; effective secant stiffnesses under one load,
    elongations up to 23 %): the isotropic Y from each line (jaws 2, 4, 8 cm wide), and the orthotropic (Y_a along the
    short edge, Y_b along the long, the shear G) that meets all three with 4 cm jaws.  eps_sld: (short, long, diagonal)
    in %."""
    from theory import pull_test as P
    a, b = size
    iso = {}
    for line, e in zip(P.LINES, eps_sld):
        iso[line] = {f"{w * 100:g} cm": F_PULL * P.compliance(a, b, line, w, P.DX_ORTHO) / (e / 100)
                     for w in (0.02, 0.04, 0.08)}
    return dict(isotropic_Y=iso, orthotropic=P.orthotropic(a, b, tuple(e / 100 for e in eps_sld)))


def params():
    """Every tested cloth's parameters: rho_A of the layer (and of the sheet the drape test sees), the membrane from
    the elongations, the friction, the literature's bending lengths for its kinds, the drape tests."""
    cls = class_c()
    out = {}
    for name, f in HCOS.items():
        a, b = f["size"]
        rho = f["mass"] / (a * b)
        length, width, diag = f["elongation_lwd"]
        out[name] = dict(set="HCOS", rho_a=rho, rho_a_sheet=rho * f["layers"], layers=f["layers"],
                         tests={f["geom"]: dict(drape=f["drape"], geom=f["geom"], layers=f["layers"])},
                         elongation=dict(length=length, width=width, diagonal=diag), friction=None,
                         load="assumed 0.5 kg" if HCOS_LOAD_ASSUMED else "0.5 kg",
                         membrane=pull(f["size"], (width, length, diag)), kinds=CLASS[name],
                         class_c={k: cls[k] for k in CLASS[name]})
    for name, f in COLTRARO.items():
        short, long_, diag = f["elongation_sld"]
        tests = {t: dict(drape=d, size_cm=(sa, sb), plate_cm=p, geom=geom_of(sa, sb, p),
                         layers=2 if t == "a2_folded" else 1) for t, (d, sa, sb, p) in f["tests"].items()}
        mem = {s: pull(COLTRARO_SIZE[s], f["elongation_sld"]) for s in ("a3", "a2")}
        out[name] = dict(set="Coltraro", rho_a=f["rho_a"], tests=tests,
                         elongation=dict(short=short, long=long_, diagonal=diag), friction=f["friction"],
                         load="0.5 kg", membrane=mem, kinds=CLASS[name], class_c={k: cls[k] for k in CLASS[name]})
    return out


def main():
    out = dict(cantilever=cantilever(), kes=kes(), kes_secant=kes_secant(), class_c=class_c(), cloths=params(),
               friction=FRICTION)
    p = C.RESULTS / "real_cloth" / "params.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1, default=float))
    for k, v in out["cantilever"].items():
        print(f"{k:18s} rho {v['rho_a'] * 1e3:6.1f} g/m2  D {v['D_warp'] * 1e6:6.2f}/{v['D_weft'] * 1e6:6.2f} uN m  "
              f"c {v['c_warp'] * 1e3:5.1f}/{v['c_weft'] * 1e3:5.1f} mm  iso D {v['D'] * 1e6:6.2f} c {v['c'] * 1e3:5.1f}"
              + ("  (one value)" if v["one_value"] else ""))
    for k, v in out["kes"].items():
        print(f"{k:18s} rho {v['rho_a'] * 1e3:6.1f}  D {v['D_warp'] * 1e6:5.2f}/{v['D_weft'] * 1e6:5.2f} uN m  c "
              f"{v['c'] * 1e3:5.1f} mm  G_kes {v['G_kes']}  Y490 {v.get('Y_secant_490')}")
    print("KES secant:", out["kes_secant"])
    print("class c (mm):", {k: tuple(round(x * 1e3, 2) for x in v) for k, v in out["class_c"].items()})
    for k, v in out["cloths"].items():
        m = v["membrane"] if v["set"] == "HCOS" else v["membrane"]["a3"]
        o, iso = m["orthotropic"], m["isotropic_Y"]
        print(f"{k:14s} rho {v['rho_a'] * 1e3:6.1f}  Y(4 cm) short {iso['short']['4 cm']:6.0f} long "
              f"{iso['long']['4 cm']:6.0f} diag {iso['diagonal']['4 cm']:6.0f}; ortho Ya {o['Y_a']:6.0f} "
              f"Yb {o['Y_b']:6.0f} G {o['G'] and round(o['G'], 1)} settled {o['settled']}")


if __name__ == "__main__":
    main()

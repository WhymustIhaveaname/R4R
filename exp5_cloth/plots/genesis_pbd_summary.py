"""Tables of the Genesis PBD cloth results (results/genesis_pbd/*.json), with the scaling laws of the theory.

Strip, zero compliance: D_eff / D = (omega / omega_0)^2, against 9 r rho_A dx^4 / (64 h^2) (equilateral mesh).
h_max(dx) is the step at which zero compliance (r = 0.1) gives omega_0, from the eigenvalue mu_1 of G:
p = 1 - 0.1 mu_1, omega_0 h_max = hypot(acos sqrt p, ln p / 2).  The compliance fit then scales as
alpha* = A^2 dx^2 Y(h / h_max) and the relaxation fit as r* = 0.1 (h / h_max)^2 (small r mu).

The relaxation's own map: zero compliance on an equilateral mesh gives D_eff = 9 r rho_A dx^4 / (64 h^2), so the
nominal relaxation for D is r_nom = 64 h^2 D / (9 rho_A dx^4) and D*/D (relax) = r* / r_nom.

Hanging sheet: Pi = g L h^2 / (n_s r_s dx^2) measures the stretch per step (a 1D chain stretches by exactly Pi in the
linear range); the eigenmode's damping is omega h / 2, and its frequency S_n(dx) / sqrt(length / L), S_n the
step's limit at h -> 0 (the equal-mass sheet).

  python plots/genesis_pbd_summary.py
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))          # exp5_cloth, for its packages

from theory import common as C  # noqa: E402
from engines import genesis_pbd_cloth as G  # noqa: E402
from engines import hang  # noqa: E402
from engines import strip  # noqa: E402

R = G.RESULTS


def h_max(mu, r=0.1):
    p = 1 - r * mu
    return np.hypot(np.arccos(np.sqrt(p)), np.log(p) / 2) / strip.omega_continuum()


def strip_table():
    rows = json.loads((R / "strip.json").read_text())
    print("Strip (L 10 cm, W 4 cm, A = 1e-5 m tip), Genesis vs theory")
    print(" dx    h      N  | zero: w/w0   theory     D_eff/D  equil.  zeta    | alpha*      th/gs-1   D*/D(XPBD)  zeta   "
          "w2/w2_0 | alpha*_c    c*[kg/m]  misfit  w2/w2_0 zeta2 | relax*  D*/D(relax) r_max  zeta     w2/w2_0 | "
          "h/h_max alpha*/(A dx)^2")
    for r in rows:
        z = r["zero"]
        hm = h_max(r["mu1"])
        s = (f"{r['dx'] * 100:4.2f} {r['h'] * 1e3:6.3f} {r['n_particles']:4d} | {z['omega_ratio']:9.5f} "
             f"{z['theory']['omega_ratio']:9.5f} {z['D_eff_ratio']:9.4g} {r['D_eff_equilateral']:7.4g} {z['zeta']:.5f} |")
        a = r.get("alpha", {})
        if "alpha" in a:
            s += (f" {a['alpha']:.4e} {a['theory']['alpha'] / a['alpha'] - 1:+.1e} {a['D_ratio']:.3e} {a['zeta']:.5f} "
                  f"{a['mode2']['omega_ratio']:.4f} |")
        else:
            s += " " + "-" * 49 + " |"
        c = r.get("alpha_c", {})
        if "alpha" in c:
            s += (f" {c['alpha']:.4e} {c['c']:.3e} {c['misfit']:.1e} {c['mode2']['omega_ratio']:.4f} "
                  f"{c['mode2']['zeta']:.4f} |")
        else:
            s += " " + "-" * 45 + " |"
        x = r.get("relax", {})
        if "relax" in x and np.isfinite(x["relax"]):
            r_nom = 64 * r["h"] ** 2 * C.D0 / (9 * C.RHO_A * r["dx"] ** 4)
            s += (f" {x['relax']:.4e} {x['relax'] / r_nom:.4f} {r['r_max']:.3f} {x['zeta']:.6f} "
                  f"{x['mode2']['omega_ratio']:.4f} |")
        else:
            s += f" {'-' * 10} {'-' * 6} {r['r_max']:.3f} {'-' * 15} |"
        s += f" {r['h'] / hm:6.3f}"
        if "alpha" in a:
            s += f" {a['alpha'] / (r['amp'] * r['dx']) ** 2:.4e}"
        print(s)


def hang_table():
    rows = json.loads((R / "hang.json").read_text())
    S = {r["dx"]: [m["eig"]["omega_ratio"] for m in r["modes"]] for r in rows
         if r["n_s"] == 4 and abs(r["h"] - H_LIMIT) < 1e-12}
    print("\nHanging sheet (L 40 cm, W 20 cm, bending off, A = 1e-3 m): Genesis, and the step's eigenmode")
    print(" n_s  dx   h      N   length  (len-1)/Pi | mode n: Genesis w/w0 zeta [eigenmode w/w0, zeta; omega h/2; "
          "S_n/sqrt(length)]")
    for r in rows:
        Pi = C.G * hang.L * r["h"] ** 2 / (r["n_s"] * r["r_s"] * r["dx"] ** 2)
        s = (f"{r['n_s']:3d} {r['dx'] * 100:4.0f} {r['h'] * 1e3:6.2f} {r['n_particles']:4d} {r['length_ratio']:.4f} "
             f"{(r['length_ratio'] - 1) / Pi:.3f} |")
        for k, m in enumerate(r["modes"]):
            e = m["eig"]
            w = e.get("omega_ratio", np.nan) * hang.omega_continuum(m["mode"] - 1)
            s += (f" {m['omega_ratio']:.4f} {m['zeta']:.4f} [{e.get('omega_ratio', np.nan):.4f} "
                  f"{e.get('zeta', np.nan):.4f}; {w * r['h'] / 2:.4f}; {S[r['dx']][k] / np.sqrt(r['length_ratio']):.4f}] |")
        print(s)


H_LIMIT = 1e-4      # the hanging sheet's smallest step, taken as the limit h -> 0

if __name__ == "__main__":
    strip_table()
    hang_table()

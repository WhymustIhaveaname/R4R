"""The clamped strip in Genesis's PBD cloth on the (h, dx) grid: the stiffest bending, and the fits.

Per point (dx = particle_size, h = substep), tip amplitude A = 1e-5 m:
  zero      bending_compliance 0 (1e-30) at the default relaxation 0.1: the stiffest the dihedral constraint gets in
            one sweep.  Above omega_0 a compliance can bring the frequency down; below, nothing reaches omega_0.
  alpha     bending_compliance fitted to omega_1, air_resistance 0: PBD's own zeta.
  alpha_c   bending_compliance and air_resistance fitted to (omega_1, ZETA0).
  relax     bending_relaxation fitted to omega_1 at zero compliance: the knob that is linear (genesis_pbd_theory.py).
  mode2     omega_2 / omega_2,0 and zeta_2 at each fitted set.

Each fit is solved first on the reduced step of genesis_pbd_theory.py (z only, sin psi = psi, Genesis's scaling of
the compliance), which reproduces Genesis to about 1e-6 in omega without drag; Genesis then runs at that value and
Newton steps with the theory's Jacobian correct it, until omega is within 1e-5 (and zeta within 1e-5) or 4 runs.

D*/D for a compliance uses the XPBD hinge map: a dihedral constraint of compliance alpha is a hinge of stiffness
1 / alpha, and a plate of rigidity D on an equilateral mesh is k_e = 2 D / sqrt(3), so alpha_nom = sqrt(3) / (2 D)
and D*/D = alpha_nom / alpha*.  For the zero-compliance run, D_eff / D = (omega / omega_0)^2.

  python runs/genesis_pbd_strip.py --count
  python runs/genesis_pbd_strip.py --task i        # one (dx, h) point, written to results/genesis_pbd/strip_parts/
  python runs/genesis_pbd_strip.py --merge
  python runs/genesis_pbd_strip.py --amplitude     # alpha* against the amplitude
  python runs/genesis_pbd_strip.py --precision 32  # the dead zone of float32 (and --precision 64 to compare)
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))          # exp5_cloth, for its packages

from theory import common as C  # noqa: E402
from engines import genesis_pbd_cloth as G  # noqa: E402
from theory import genesis_pbd_theory as T  # noqa: E402

AMP = 1e-5                     # m, tip amplitude
ALPHA_NOM = T.alpha_nominal()
DXS = (0.02, 0.01, 0.005, 0.0025)
HS = (10e-3, 5e-3, 2e-3, 1e-3, 5e-4, 2e-4, 1e-4, 5e-5)
PARTS = G.RESULTS / "strip_parts"
MIN_RTF = 0.01
TOL = 1e-5
MAX_GS = 4


def tasks():
    return [(dx, h) for dx in DXS for h in HS]


def newton(theory_at, genesis_at, x0, target, steps=1e-3, log=print):
    """Solve genesis_at(x) = target from x0, with the Jacobian of theory_at (finite differences)."""
    x = np.array(x0, float)
    calls = []
    for _ in range(MAX_GS):
        g = np.asarray(genesis_at(x), float)
        calls.append(dict(x=x.tolist(), y=g.tolist()))
        log(f"    genesis at {np.round(x, 8).tolist()}: {np.round(g, 8).tolist()}")
        r = g - target
        if not np.all(np.isfinite(r)):
            return x, g, calls, False
        if np.all(np.abs(r) < TOL):
            return x, g, calls, True
        t0 = np.asarray(theory_at(x), float)
        J = np.empty((len(target), len(x)))
        for j in range(len(x)):
            dxj = np.zeros(len(x))
            dxj[j] = steps if j == 0 else max(steps, 1e-3 * abs(x[j]))
            J[:, j] = (np.asarray(theory_at(x + dxj), float) - t0) / dxj[j]
        dx_ = np.linalg.lstsq(J, r, rcond=None)[0]
        x = x - dx_ * min(1.0, 0.5 / max(np.abs(dx_).max(), 1e-300))    # at most 0.5 in each coordinate
    g = np.asarray(genesis_at(x), float)
    calls.append(dict(x=x.tolist(), y=g.tolist()))
    return x, g, calls, bool(np.all(np.abs(g - target) < TOL))


def fit_alpha(cl, th, h, amp=AMP, log=print):
    """bending_compliance fitted to omega_1, no drag."""
    ta = th.fit_alpha(h, amp=amp)
    if not np.isfinite(ta["alpha"]):
        return dict(theory=ta)
    log(f"  theory alpha* {ta['alpha']:.6e}")

    def gen(x):
        r = cl.run(amp=amp, bending_compliance=float(np.exp(x[0])), air_resistance=0.0)
        gen.last = r
        return [np.log(r["omega_ratio"])]

    def the(x):
        return [np.log(th.simulate(h, float(np.exp(x[0])), amp=amp)["omega_ratio"])]

    x, g, calls, ok = newton(the, gen, [np.log(ta["alpha"])], np.zeros(1), log=log)
    a = float(np.exp(x[0]))
    return dict(alpha=a, D_ratio=ALPHA_NOM / a, omega_ratio=float(np.exp(g[0])), zeta=gen.last["zeta"],
                converged=ok, theory=ta, calls=calls, rtf=gen.last["rtf"])


def fit_alpha_c(cl, th, h, a_guess, amp=AMP, log=print):
    """bending_compliance and air_resistance fitted to (omega_1, ZETA0).  The drag parameter is
    z = air_resistance * amp / m (quadratic drag c |v| v at the speed amp omega damps at about c amp / m)."""
    cs = cl.mass / amp

    def the(x):
        r = th.simulate(h, float(np.exp(x[0])), c=max(x[1], 0.0) * cs, amp=amp)
        return [np.log(r["omega_ratio"]), r["zeta"]]

    def gen(x):
        r = cl.run(amp=amp, bending_compliance=float(np.exp(x[0])), air_resistance=max(x[1], 0.0) * cs)
        gen.last = r
        return [np.log(r["omega_ratio"]), r["zeta"]]

    from scipy.optimize import least_squares
    # the drag lowers the frequency, so the compliance comes down with it: two starts, the better one kept
    res = None
    for x0 in ([np.log(a_guess), C.ZETA0], [np.log(a_guess) - 2.0, 0.35]):
        rr = least_squares(lambda x: np.array(the(x)) - [0.0, C.ZETA0], x0, method="lm",
                           diff_step=1e-4, xtol=1e-10, ftol=1e-12, max_nfev=60)
        if res is None or not np.linalg.norm(res.fun) <= np.linalg.norm(rr.fun):
            res = rr
        if np.linalg.norm(res.fun) < 1e-6:
            break
    xt = res.x
    log(f"  theory alpha* {np.exp(xt[0]):.6e} c* {xt[1] * cs:.4e} (misfit {np.linalg.norm(res.fun):.2e})")
    x, g, calls, ok = newton(the, gen, xt, np.array([0.0, C.ZETA0]), log=log)
    a = float(np.exp(x[0]))
    return dict(alpha=a, D_ratio=ALPHA_NOM / a, c=float(max(x[1], 0.0) * cs), omega_ratio=float(np.exp(g[0])),
                zeta=float(g[1]), converged=ok, misfit=float(np.hypot(g[0], g[1] - C.ZETA0)),
                theory=dict(alpha=float(np.exp(xt[0])), c=float(xt[1] * cs), misfit=float(np.linalg.norm(res.fun))),
                calls=calls)


def fit_relax(cl, th, h, amp=AMP, log=print):
    """bending_relaxation at zero compliance fitted to omega_1."""
    tr = th.fit_relax(h, amp=amp)
    if not np.isfinite(tr["relax"]):
        return dict(theory=tr)
    log(f"  theory relax* {tr['relax']:.6e} (r_max {tr['r_max']:.4f})")

    def gen(x):
        r = cl.run(amp=amp, bending_compliance=G.ALPHA_ZERO, bending_relaxation=float(np.exp(x[0])), air_resistance=0.0)
        gen.last = r
        return [np.log(r["omega_ratio"])]

    def the(x):
        return [np.log(th.simulate(h, 0.0, float(np.exp(x[0])), amp=amp)["omega_ratio"])]

    x, g, calls, ok = newton(the, gen, [np.log(tr["relax"])], np.zeros(1), log=log)
    return dict(relax=float(np.exp(x[0])), omega_ratio=float(np.exp(g[0])), zeta=gen.last["zeta"], converged=ok,
                theory=tr, calls=calls)


def mode2(cl, **params):
    r = cl.run(mode=1, amp=AMP, **params)
    return dict(omega_ratio=r["omega_ratio"], zeta=r["zeta"])


def run_task(i):
    dx, h = tasks()[i]
    out = PARTS / f"dx{dx * 1e3:.1f}mm_h{h * 1e6:.0f}us.json"
    if out.exists():
        return out.name
    t0 = time.time()
    cl = G.Strip(dx, h)
    th = T.StripTheory(cl)
    cl.fmax = lambda r, mode: th.linear_mode(h, r, mode=mode)["omega_ratio"]
    j, mu, ov = th.mode_overlap()
    row = dict(dx=dx, h=h, n_particles=len(cl.X), n_fixed=int(cl.fixed.sum()), n_hinges=len(cl.inner),
               mass=cl.mass, amp=AMP, edge_mean=float(cl.edge_len.mean()), edge_std=float(cl.edge_len.std()),
               mu1=mu, overlap1=ov, r_max=th.r_max(), D_eff_equilateral=T.d_eff_equilateral(h, dx) / C.D0)
    # Zero compliance is linear, so its run starts R times faster, R its predicted omega / omega_0, and moves as far
    # as a run at omega_0: started at AMP, a stiff run's angles fall to where acos(n1 . n2) has lost its digits
    # (psi^2 / 2 near float64's epsilon), and Genesis's bending becomes noise.
    R = th.linear_mode(h, 0.1)["omega_ratio"]
    amp0 = AMP * max(1.0, R if np.isfinite(R) else 1.0)
    r0 = cl.run(amp=amp0, bending_compliance=G.ALPHA_ZERO, air_resistance=0.0)
    row["zero"] = {k: r0[k] for k in ("omega_ratio", "zeta", "rtf", "wall")}
    row["zero"]["amp"] = amp0
    row["zero"]["D_eff_ratio"] = r0["omega_ratio"] ** 2
    row["zero"]["theory"] = th.linear_mode(h, 0.1)
    row["zero"]["theory_sim"] = th.simulate(h, 0.0, amp=amp0)
    print(f"dx {dx * 1e3:.1f} mm h {h * 1e3:.3f} ms: zero compliance omega/omega0 {r0['omega_ratio']:.6f} "
          f"(theory {row['zero']['theory']['omega_ratio']:.6f}) zeta {r0['zeta']:.6f} rtf {r0['rtf']:.3f}", flush=True)
    if r0["rtf"] < MIN_RTF:
        row["skipped"] = "slower than 0.01x real time"
    else:
        if np.isfinite(r0["omega_ratio"]) and r0["omega_ratio"] > 1:
            fa = fit_alpha(cl, th, h)
            row["alpha"] = fa
            if "alpha" in fa:
                fa["mode2"] = mode2(cl, bending_compliance=fa["alpha"], air_resistance=0.0)
                print(f"  alpha* {fa['alpha']:.6e} (D*/D {fa['D_ratio']:.4e}) zeta {fa['zeta']:.6f}; mode 2 "
                      f"{fa['mode2']['omega_ratio']:.5f} {fa['mode2']['zeta']:.5f}", flush=True)
                fc = fit_alpha_c(cl, th, h, fa["alpha"])
                row["alpha_c"] = fc
                fc["mode2"] = mode2(cl, bending_compliance=fc["alpha"], air_resistance=fc["c"])
                print(f"  alpha* {fc['alpha']:.6e} c* {fc['c']:.4e} misfit {fc['misfit']:.2e}; mode 2 "
                      f"{fc['mode2']['omega_ratio']:.5f} {fc['mode2']['zeta']:.5f}", flush=True)
        fr = fit_relax(cl, th, h)
        row["relax"] = fr
        if "relax" in fr:
            fr["mode2"] = mode2(cl, bending_compliance=G.ALPHA_ZERO, bending_relaxation=fr["relax"], air_resistance=0.0)
            print(f"  relax* {fr['relax']:.6e} zeta {fr['zeta']:.6f}; mode 2 {fr['mode2']['omega_ratio']:.5f} "
                  f"{fr['mode2']['zeta']:.5f}", flush=True)
    row["seconds"] = time.time() - t0
    PARTS.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(row, indent=1, default=float))
    return out.name


def refit_alpha_c(i):
    """Redo the drag fit of a finished point (after a failed fit), in place in its JSON."""
    dx, h = tasks()[i]
    out = PARTS / f"dx{dx * 1e3:.1f}mm_h{h * 1e6:.0f}us.json"
    row = json.loads(out.read_text())
    cl = G.Strip(dx, h)
    th = T.StripTheory(cl)
    cl.fmax = lambda r, mode: th.linear_mode(h, r, mode=mode)["omega_ratio"]
    fc = fit_alpha_c(cl, th, h, row["alpha"]["alpha"])
    fc["mode2"] = mode2(cl, bending_compliance=fc["alpha"], air_resistance=fc["c"])
    row["alpha_c"] = fc
    print(f"  alpha* {fc['alpha']:.6e} c* {fc['c']:.4e} misfit {fc['misfit']:.2e}; mode 2 "
          f"{fc['mode2']['omega_ratio']:.5f} {fc['mode2']['zeta']:.5f}", flush=True)
    out.write_text(json.dumps(row, indent=1, default=float))


def merge():
    rows = [json.loads(p.read_text()) for p in sorted(PARTS.glob("*.json"))]
    rows.sort(key=lambda r: (-r["dx"], -r["h"]))
    (G.RESULTS / "strip.json").write_text(json.dumps(rows, indent=1))
    print("merged", len(rows))


def amplitude_study(dx=0.01, h=5e-4):
    """alpha* against the tip amplitude, and each alpha* run at the other amplitudes."""
    cl = G.Strip(dx, h)
    th = T.StripTheory(cl)
    cl.fmax = lambda r, mode: th.linear_mode(h, r, mode=mode)["omega_ratio"]
    rows = []
    for amp in (1e-6, 1e-5, 1e-4, 1e-3):
        fa = fit_alpha(cl, th, h, amp=amp)
        a = fa["alpha"]
        # the same compliance at the other amplitudes
        others = {f"{b:.0e}": cl.run(amp=b, bending_compliance=a, air_resistance=0.0)["omega_ratio"]
                  for b in (1e-6, 1e-5, 1e-4, 1e-3)}
        rows.append(dict(amp=amp, alpha=a, D_ratio=ALPHA_NOM / a, zeta=fa["zeta"], omega_ratio_at=others,
                         theory_alpha=fa["theory"]["alpha"]))
        print(f"amp {amp:.0e}: alpha* {a:.6e} (theory {fa['theory']['alpha']:.6e}), omega/omega0 at other amplitudes "
              f"{others}", flush=True)
    out = dict(dx=dx, h=h, rows=rows)
    (G.RESULTS / "strip_amplitude.json").write_text(json.dumps(out, indent=1, default=float))


def precision_study(precision, dx=0.01, h=5e-4):
    """The same runs at float32 (Genesis's default precision) and float64: near flat, 1 + n1 . n2 = psi^2 / 2 falls
    below float32's epsilon for psi below about 3e-4 rad, and the dihedral constraint then sees a flat hinge."""
    cl = G.Strip(dx, h, precision=precision)
    rows = []
    for amp in (1e-5, 1e-4, 1e-3, 1e-2):
        for alpha in (G.ALPHA_ZERO, 1e-6):
            r = cl.run(amp=amp, bending_compliance=alpha, air_resistance=0.0)
            rows.append(dict(amp=amp, alpha=alpha, omega_ratio=r["omega_ratio"], zeta=r["zeta"]))
            print(f"{precision}: amp {amp:.0e} alpha {alpha:.0e}: omega/omega0 {r['omega_ratio']:.6f} "
                  f"zeta {r['zeta']:.6f}", flush=True)
    (G.RESULTS / f"strip_precision{precision}.json").write_text(
        json.dumps(dict(dx=dx, h=h, precision=precision, rows=rows), indent=1, default=float))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", type=int)
    ap.add_argument("--count", action="store_true")
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--amplitude", action="store_true")
    ap.add_argument("--precision")
    ap.add_argument("--refit-c", type=int)
    args = ap.parse_args()
    if args.count:
        print(len(tasks()))
    elif args.merge:
        merge()
    elif args.amplitude:
        amplitude_study()
    elif args.precision:
        precision_study(args.precision)
    elif args.refit_c is not None:
        refit_alpha_c(args.refit_c)
    elif args.task is not None:
        print("done", run_task(args.task), flush=True)

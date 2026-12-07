"""Step 0a, the clamped strip, in Genesis's FEM.Cloth through libuipc (genesis_ipc_cloth.py).

strip.py's test: L = 0.1 m, W = 0.04 m, clamped over one cell at x <= 0, no gravity, rho_A, D0,
Y0, nu = 0 (Genesis: 1e-6).  The run starts flat with the velocity of the cantilever's mode
(tip amplitude U_TIP), and its z motion is projected on the mode with libuipc's vertex masses.
There is no damping parameter: D* is fitted to omega_1, and zeta is the scheme's own.

  python runs/genesis_ipc_strip.py check            # a few points against the linear prediction
  python runs/genesis_ipc_strip.py flow [kind ...]  # the (h, dx) grid, JSON in results/genesis_ipc/
  python runs/genesis_ipc_strip.py flow alternating --edges beta   # kappa by edge (the diagonals half the axis
                                                    # edges'), results/genesis_ipc/strip_alternating_beta.json
  python runs/genesis_ipc_strip.py cells            # the linear model's kappa*/(D/2) = 1/S_D on every whole number of
                                                    # cells, 4 to 40: results/genesis_ipc/strip_cells.json (recipe.py)
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))          # exp5_cloth, for its packages

from theory import common as C  # noqa: E402
from engines import strip  # noqa: E402
from engines import genesis_ipc_cloth as G  # noqa: E402
from theory import genesis_ipc_linear as GL  # noqa: E402

U_TIP = 1e-5          # m, the tip's amplitude
DXS = (0.02, 0.01, 0.005, 0.0025)
HS = (1e-3, 2e-3, 5e-3, 1e-2, 2e-2)
OUT = C.RESULTS / "genesis_ipc"
# r = 0.5 m: stretch and shear both physical (genesis_ipc_cloth.material); the physical half
# thickness ("thin") gives the same omega to 1e-7 (n = 20, h = 1 ms) and runs 2.3 times slower
MEMBRANE = "exact"


def run(kind, n, h, D_ratio=1.0, mode=0, amp=U_TIP, membrane=MEMBRANE, tol=None, n_periods=strip.N_PERIODS,
        return_series=False, edges="uniform"):
    pts, tris, dx = strip.mesh(kind, n)
    w0 = strip.omega_continuum(mode)
    fixed = pts[:, 0] <= 1e-12
    shape = strip.phi(pts[:, 0], mode) / strip.phi(np.array([strip.L]), mode)[0]
    shape[fixed] = 0.0
    vel = np.zeros_like(pts)
    vel[:, 2] = amp * w0 * shape
    mat = G.material(C.D0 * D_ratio, C.Y0, C.RHO_A, membrane=membrane)
    scene, ent, masses = G.build(pts, tris, h, mat, fixed, velocity=vel, tol=tol, edges=edges)
    try:
        wts = masses * shape / np.sum(masses * shape * shape)
        n_steps = int(round(n_periods * 2 * np.pi / w0 / h))
        every = max(1, n_steps // strip.N_SAMPLES)
        steps, q, rest, speed = G.rollout(scene, ent, n_steps, every, wts, pts, shape=shape, h=h)
    finally:
        G.release(scene)
    out = dict(kind=kind, n=n, dx=dx, h=h, D_ratio=D_ratio, mode=mode + 1, amp=amp, membrane=membrane,
               speed=speed, n_vertices=len(pts), edges=edges)
    if q is None:
        out.update(omega=np.nan, zeta=np.nan, skipped=True)
        print(f"skipped: {speed:.4f}x real time", flush=True)
        return out
    w, z = C.measure(steps * h, q, w0, 0.01)
    out.update(omega=w, zeta=z, omega_ratio=w / w0, rest_over_amp=float(np.nanmax(rest) / amp))
    if return_series:
        out.update(t=steps * h, q=q, masses=masses)
    return out


def predicted(kind, n, h, mode=0, D_ratio=1.0, edges="uniform"):
    """omega and zeta from the linear modes of libuipc's discrete strip and backward Euler."""
    pts, tris, dx = strip.mesh(kind, n)
    free = pts[:, 0] > 1e-12
    ws, V = GL.modes(pts, tris, free, C.D0 * D_ratio / 2, C.RHO_A, k=6, edges=edges)
    # the mesh's mode closest in shape to the cantilever's
    shape = strip.phi(pts[:, 0], mode)
    shape[~free] = 0
    m = GL.vertex_masses(pts, tris, C.RHO_A)
    overlap = [abs(np.sum(m * shape * V[:, j])) / np.sqrt(np.sum(m * V[:, j] ** 2) * np.sum(m * shape**2))
               for j in range(V.shape[1])]
    j = int(np.argmax(overlap))
    w_s = ws[j]
    wn, z = G.be_map(h, w_s)
    return dict(omega_s=float(w_s), omega_pred=float(wn), zeta_pred=float(z), overlap=float(overlap[j]), index=j)


def fit_point(kind, n, h, max_iter=4, **kw):
    """D*/D with omega_1 = the continuum's.  omega_s grows as sqrt(D) (the bending is linear), so
    one rollout gives D* = D (w*/w_s)^2 with w* = be_inverse(h, omega0); further rollouts refine it
    by the secant in ln D."""
    w0 = strip.omega_continuum(0)
    target = G.be_inverse(h, w0)          # the spatial frequency backward Euler maps onto w0
    runs = []
    Dr = 1.0
    for it in range(max_iter):
        r = run(kind, n, h, D_ratio=Dr, **kw)
        runs.append(r)
        if r.get("skipped") or not np.isfinite(r["omega"]):
            break
        err = np.log(r["omega"] / w0)
        if abs(err) < 1e-5:
            break
        w_s = G.be_inverse(h, r["omega"])
        Dr = Dr * (target / w_s) ** 2
    return runs


def check():
    for kind, n, h in [("grid", 10, 1e-3), ("grid", 10, 1e-2), ("grid", 20, 1e-3)]:
        t0 = time.time()
        r = run(kind, n, h)
        p = predicted(kind, n, h)
        print(f"{kind} n {n} h {h * 1e3:g} ms: omega/omega0 {r['omega_ratio']:.6f} (linear pred "
              f"{p['omega_pred'] / strip.omega_continuum():.6f}), zeta {r['zeta']:.6f} (pred {p['zeta_pred']:.6f}),"
              f" rest/amp {r['rest_over_amp']:.2e}, speed {r['speed']:.3f}x, {time.time() - t0:.1f} s", flush=True)


def flow(kind, path=None, edges="uniform"):
    """The (h, dx) grid of one mesh: per point the rollout at D0 (its omega and the spatial
    frequency omega_s backward Euler maps onto it), the fit of D* to omega_1, and mode 2 at D*.
    Written to results/genesis_ipc/strip_<kind>.json (strip_<kind>_beta.json with kappa by edge) after every
    point; done points are kept.  With edges "beta", D* is the axis edges' (D*/2 their kappa), the diagonals half."""
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / (f"strip_{kind}.json" if edges == "uniform" else f"strip_{kind}_{edges}.json") if path is None else path
    res = json.loads(path.read_text()) if path.exists() else {}
    w0 = [strip.omega_continuum(i) for i in range(2)]
    for dx in DXS:
        n = int(round(strip.L / dx))
        for h in HS:
            key = f"dx={dx:g} h={h:g}"
            if key in res:
                continue
            t0 = time.time()
            runs = fit_point(kind, n, h, edges=edges)
            r0, rf = runs[0], runs[-1]
            p1 = predicted(kind, n, h, 0, edges=edges)
            p2 = predicted(kind, n, h, 1, edges=edges)
            pt = dict(kind=kind, dx=dx, n=n, h=h, membrane=MEMBRANE, amp=U_TIP, tol=G.TOL, speed=r0["speed"], edges=edges,
                      skipped=bool(r0.get("skipped", False)), mode1_D0=r0, fit_runs=runs[1:],
                      linear_mode1=p1, linear_mode2=p2)
            if not pt["skipped"]:
                w_s = G.be_inverse(h, r0["omega"])
                T = (G.be_inverse(h, w0[0]) / w0[0]) ** 2
                pt.update(omega_s=w_s, S_omega=w_s / w0[0], S_D=(w_s / w0[0]) ** 2, T=T,
                          D_star=rf["D_ratio"], omega_fit_ratio=rf["omega_ratio"], zeta_star=rf["zeta"],
                          D_star_pred=T / (p1["omega_s"] / w0[0]) ** 2,
                          zeta_star_pred=G.be_map(h, G.be_inverse(h, w0[0]))[1])
                r2 = run(kind, n, h, D_ratio=rf["D_ratio"], mode=1, edges=edges)
                pt["mode2_Dstar"] = r2
                w2s = p2["omega_s"] * np.sqrt(rf["D_ratio"])
                pt["mode2_pred"] = dict(zip(("omega", "zeta"), G.be_map(h, w2s)))
                pt["mode2_pred"]["omega_ratio"] = pt["mode2_pred"]["omega"] / w0[1]
            pt["wall"] = time.time() - t0
            res[key] = pt
            path.write_text(json.dumps(res, indent=1, default=float))
            if pt["skipped"]:
                print(f"{kind} {key}: skipped ({r0['speed']:.4f}x real time)", flush=True)
            else:
                print(f"{kind} {key}: S_D {pt['S_D']:.5f} (lin {(p1['omega_s'] / w0[0]) ** 2:.5f})  D*/D "
                      f"{pt['D_star']:.5f} (pred {pt['D_star_pred']:.5f}, w/w0 {pt['omega_fit_ratio']:.7f}, "
                      f"{len(runs)} runs)  zeta* {pt['zeta_star']:.5f} (pred {pt['zeta_star_pred']:.5f})  mode 2: "
                      f"w/w0 {r2.get('omega_ratio', np.nan):.4f} (pred {pt['mode2_pred']['omega_ratio']:.4f}) "
                      f"zeta {r2['zeta']:.4f} (pred {pt['mode2_pred']['zeta']:.4f})  speed {r0['speed']:.3f}x "
                      f"{pt['wall']:.0f} s", flush=True)
    return res


CELLS = range(4, 41)       # cells on the strip's 10 cm: 25 to 2.5 mm, ny = round(4 cm / dx) across (strip.mesh)


def cells():
    """kappa*/(D/2) = 1 / S_D of the linear model (predicted: the mesh's mode nearest the cantilever's) on the strip
    of every whole number of cells in CELLS, for each mesh and, on the alternating one, kappa by edge; the value the
    runs of a given number of cells use (swing.py's hanging sheet takes the strip of swing.strip_cells cells).  Into
    results/genesis_ipc/strip_cells.json: {key: [[cells, dx, kappa*/(D/2)], ...]}."""
    w0 = strip.omega_continuum(0)
    out = {}
    for key, kind, edges in (("alternating", "alternating", "uniform"), ("alternating_beta", "alternating", "beta"),
                             ("grid", "grid", "uniform"), ("unstructured", "unstructured", "uniform")):
        out[key] = [[n, strip.L / n, float((w0 / predicted(kind, n, 1e-3, edges=edges)["omega_s"]) ** 2)] for n in CELLS]
        print(key, [round(r[2], 4) for r in out[key]], flush=True)
    (OUT / "strip_cells.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "check"
    if cmd == "cells":
        cells()
        sys.exit()
    if cmd == "check":
        check()
    elif cmd == "flow":
        args = sys.argv[2:]
        edges = "uniform"
        if "--edges" in args:
            i = args.index("--edges")
            edges = args[i + 1]
            del args[i:i + 2]
        for kind in args or ["grid"]:
            flow(kind, edges=edges)

"""Checks of the Genesis/libuipc cloth runs: masses, tolerances, membrane, amplitude, defaults.

  python runs/genesis_ipc_checks.py         # results/genesis_ipc/checks.json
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
from runs import genesis_ipc_strip as S  # noqa: E402
from runs import genesis_ipc_hang as H  # noqa: E402

OUT = C.RESULTS / "genesis_ipc" / "checks.json"
# Genesis's IPCCouplerOptions leave these None, so libuipc's defaults apply: velocity_tol 0.05 m/s,
# semi-implicit termination on, PCG relative tolerance 1e-3 (scene_default_config.cpp:102-150)
DEFAULTS = {}


def masses():
    out = {}
    for name, (pts, tris) in {"strip grid n 10": strip.mesh("grid", 10)[:2],
                              "strip unstructured n 10": strip.mesh("unstructured", 10)[:2],
                              "hang grid n 10": H.mesh("grid", 10)[:2]}.items():
        mat = G.material(C.D0, C.Y0, C.RHO_A, membrane="thin")
        scene, ent, m = G.build(pts, tris, 1e-3, mat, np.zeros(len(pts), bool))
        G.release(scene)
        ref = GL.vertex_masses(pts, tris, C.RHO_A)
        out[name] = dict(total=float(m.sum()), total_area_rho=float(ref.sum()),
                         max_rel_diff_vs_area_over_3=float(np.abs(m / ref - 1).max()),
                         min_over_max=float(m.min() / m.max()))
        print(name, out[name], flush=True)
    return out


def stall():
    """Five steps of the strip at dx = 5 mm, h = 1 ms, at experiment 4's velocity_tol 1e-9 m/s."""
    out = {}
    for vt in (1e-9, 1e-8, 1e-6):
        tol = dict(newton_tolerance=vt, newton_semi_implicit_enable=False, linear_system_tolerance=1e-8)
        pts, tris, dx = strip.mesh("grid", 20)
        fixed = pts[:, 0] <= 1e-12
        shape = strip.phi(pts[:, 0]) / strip.phi(np.array([strip.L]))[0]
        shape[fixed] = 0
        vel = np.zeros_like(pts)
        vel[:, 2] = S.U_TIP * strip.omega_continuum() * shape
        scene, ent, m = G.build(pts, tris, 1e-3, G.material(C.D0, C.Y0, C.RHO_A, membrane=S.MEMBRANE), fixed,
                                velocity=vel, tol=tol)
        t0 = time.time()
        stats = []
        for _ in range(5):
            scene.step()
            stats.append(scene.sim.coupler._ipc_engine.frame_stats())
        wall = time.time() - t0
        G.release(scene)
        out[f"velocity_tol {vt:g}"] = dict(
            wall_per_step=wall / 5, newton_iterations=[s["newton_iterations"] for s in stats],
            hit_newton_limit=[s["hit_newton_limit"] for s in stats],
            hit_line_search_limit=[s["hit_line_search_limit"] for s in stats])
        print(vt, out[f"velocity_tol {vt:g}"], flush=True)
    return out


def strip_variants():
    out = {}
    cases = {
        "reference (TOL, exact, 1e-5)": dict(),
        "Genesis defaults": dict(tol=DEFAULTS),
        "velocity_tol 1e-7": dict(tol=dict(G.TOL, newton_tolerance=1e-7)),
        "membrane thin": dict(membrane="thin"),
        "amplitude 1e-4": dict(amp=1e-4),
        "amplitude 1e-6": dict(amp=1e-6),
    }
    for h in (1e-3, 1e-2):
        for name, kw in cases.items():
            if h == 1e-2 and name not in ("reference (TOL, exact, 1e-5)", "Genesis defaults"):
                continue
            r = S.run("grid", 20, h, **kw)
            out[f"h {h:g}: {name}"] = dict(omega_ratio=r.get("omega_ratio"), zeta=r["zeta"], speed=r["speed"])
            print("strip", h, name, out[f"h {h:g}: {name}"], flush=True)
    return out


def hang_variants():
    out = {}
    cases = {
        "reference (TOL, exact, 1e-3)": dict(),
        "Genesis defaults": dict(tol=DEFAULTS),
        "membrane thin": dict(membrane="thin"),
        "amplitude 1e-4": dict(amp=1e-4),
        "amplitude 1e-2": dict(amp=1e-2),
    }
    for h in (1e-3, 1e-2):
        for name, kw in cases.items():
            r = H.run("grid", 10, h, 0, **kw)
            out[f"h {h:g}: {name}"] = dict(omega_ratio=r.get("omega_ratio"), zeta=r["zeta"],
                                          zeta_BE_at_S=r.get("zeta_from_omega_s"), speed=r["speed"],
                                          settle=r["settle"])
            print("hang", h, name, out[f"h {h:g}: {name}"], flush=True)
    return out


def strip_defaults_scan():
    """Which of libuipc's defaults damps the strip (dx = 5 mm), and how it goes with h."""
    out = {}
    tol = dict(newton_tolerance=0.05, newton_semi_implicit_enable=False, linear_system_tolerance=1e-3)
    r = S.run("grid", 20, 1e-3, tol=tol)
    out["vtol 0.05 + PCG 1e-3 (semi off) h 1 ms"] = dict(omega_ratio=r["omega_ratio"], zeta=r["zeta"])
    for h in (2e-3, 5e-3, 2e-2):
        r = S.run("grid", 20, h, tol=DEFAULTS)
        ref = S.run("grid", 20, h)
        out[f"defaults h {h:g}"] = dict(omega_ratio=r["omega_ratio"], zeta=r["zeta"], ref_omega_ratio=ref["omega_ratio"],
                                        ref_zeta=ref["zeta"])
        print(h, out[f"defaults h {h:g}"], flush=True)
    return out


if __name__ == "__main__":
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    for name, f in (("masses", masses), ("stall", stall), ("strip", strip_variants), ("hang", hang_variants),
                    ("strip_defaults_scan", strip_defaults_scan)):
        if name not in res:
            res[name] = f()
            OUT.write_text(json.dumps(res, indent=1, default=float))

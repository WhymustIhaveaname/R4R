"""Step 0a, the pilot's clamped strip, in MuJoCo Warp 4.0.0 (float32), flex `discrete`.

strip.py's run, stepped by MJWarp instead of MuJoCo: the same MJCF (mjcloth.xml, rho_A, D and Y times
strip.SCALE), the same start (the cantilever's first mode as a velocity, tip 1e-5 m), the same reading (the
motion projected on the mode, C.measure).  Arms, as strip.py's: "both", the elastic membrane (elastic2d
"both"); "bend", edge equalities for the stretch (elastic2d "bend").  The fit of (D*, zeta*) is C.fit, as
run_flow.py does it; the theory is strip_theory: S(dx) from the mesh's own modes
(results/flow_mj/strip_S.json), T(h) from backward Euler.

  python runs/mjw_strip.py one --kind alternating --n 10 --h 1e-3 [--arm bend]     # one nominal run, printed
  python runs/mjw_strip.py flow [--arm bend] [--part 0/2]      # results/flow_mjw/strip_*.json
"""

import argparse
import json
import sys
import time
from pathlib import Path

import mujoco
import mujoco_warp as mjw
import numpy as np
import warp as wp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))          # exp5_cloth, for its packages

from theory import common as C  # noqa: E402
from engines import mjcloth  # noqa: E402
from engines import strip  # noqa: E402
from theory import strip_theory  # noqa: E402

OUT = C.RESULTS / "flow_mjw"
HS = (1e-3, 2e-3, 5e-3, 1e-2)
NS = (5, 10, 20, 40)


def run(kind, n, h, D_ratio=1.0, zeta=C.ZETA0, mode=0, opt=None, arm="both"):
    """(omega, zeta) of the strip's mode in MJWarp; nan if it diverged.  opt: MJWarp solver options to
    override after put_model, e.g. {"tolerance": 1e-10, "ls_tolerance": 1e-6, "iterations": 100}."""
    pts, tris, dx = strip.mesh(kind, n)
    D = C.D0 * D_ratio * strip.SCALE
    w0 = strip.omega_continuum(mode)
    t_, E = C.thickness_and_E(D, C.Y0 * strip.SCALE)
    pins = np.where(pts[:, 0] <= 1e-12)[0]
    m = mjcloth.build(pts, tris, rho_a=C.RHO_A * strip.SCALE, E=E, nu=C.NU, t=t_, beta=2 * zeta / w0, h=h,
                      integrator="discrete", pins=pins, area=(strip.L + dx) * strip.W,
                      **(dict(elastic2d="both") if arm == "both" else dict(elastic2d="bend", edge_equality=True)))
    d = mujoco.MjData(m)
    q, v = mjcloth.vertex_dofs(m, len(pts))
    free = q[:, 2] >= 0
    shape = strip.phi(pts[free, 0], mode)
    shape /= strip.phi(np.array([strip.L]), mode)[0]
    d.qvel[v[free, 2]] = strip.U_TIP * w0 * shape
    mass = mjcloth.vertex_mass(m)[free]
    wts = mass * shape / np.sum(mass * shape * shape)
    zq = q[free, 2]
    mujoco.mj_forward(m, d)             # put_data sizes the constraint rows from d: every edge equality's
    put = lambda: mjw.put_data(m, d, njmax=max(64, int(1.5 * d.nefc)))    # noqa: E731
    mw, dw = mjw.put_model(m), put()
    for k, val in (opt or {}).items():   # put_model raises the tolerance to 1e-6 (io.py); arrays are per world
        a = getattr(mw.opt, k)
        if isinstance(a, wp.array):
            a.fill_(val)
        else:
            setattr(mw.opt, k, val)
    n_steps = int(round(strip.N_PERIODS * 2 * np.pi / w0 / h))
    every = max(1, n_steps // strip.N_SAMPLES)
    graph = None
    if wp.get_device().is_cuda:
        mjw.step(mw, dw)            # compile outside the capture
        dw = put()
        with wp.ScopedCapture() as cap:     # a capture records the steps without running them
            for _ in range(every):
                mjw.step(mw, dw)
        graph = cap.graph
    ts, qs = [], []
    for k in range(n_steps // every):
        if graph is not None:
            wp.capture_launch(graph)
        else:
            for _ in range(every):
                mjw.step(mw, dw)
        qp = dw.qpos.numpy()[0]
        ts.append((k + 1) * every * h)
        qs.append(float(wts @ qp[zq]))
        if not np.isfinite(qs[-1]) or abs(qs[-1]) > 1e3 * strip.U_TIP:
            return np.nan, np.nan
    return C.measure(np.array(ts), np.array(qs), w0, zeta)


def point(kind, n, h, arm="both"):
    path = OUT / (f"strip_{kind}_discrete_n{n}_h{h * 1e3:g}ms.json" if arm == "both" else
                  f"strip_{kind}_edge_n{n}_h{h * 1e3:g}ms.json")
    if path.exists():
        return
    w0 = strip.omega_continuum()
    S = json.loads((C.RESULTS / "flow_mj" / "strip_S.json").read_text())[f"{kind}_n{n}"][0]
    e, z = strip_theory.T(h)
    t0 = time.time()
    w_n, z_n = run(kind, n, h, arm=arm)
    nominal_wall = time.time() - t0
    Dr, Z, misfit, nfev = C.fit(lambda dr, zz: run(kind, n, h, D_ratio=dr, zeta=zz, arm=arm), w0, C.ZETA0,
                                starts=((np.log(S * e), z),), diff_step=1e-3)
    rec = dict(kind=kind, arm=arm, integrator="discrete", n=n, dx=strip.L / n, h=h, omega0=w0, zeta0=C.ZETA0,
               D_ratio=Dr, zeta_star=Z, misfit=misfit, nfev=nfev, theory_D_ratio=S * e, theory_zeta=z,
               nominal_omega=w_n / w0, nominal_zeta=z_n, nominal_wall=nominal_wall, wall=time.time() - t0,
               device=str(wp.get_device()))
    OUT.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rec, indent=1))
    print(path.name, {k: round(float(v), 6) for k, v in rec.items() if k in ("D_ratio", "theory_D_ratio", "zeta_star",
                                                                             "theory_zeta", "misfit", "wall")}, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["one", "flow"])
    ap.add_argument("--kind", default="alternating")
    ap.add_argument("--kinds", default="alternating")
    ap.add_argument("--arm", default="both", choices=["both", "bend"])
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--ns", default=None, help="the meshes of the flow (default 5,10,20,40)")
    ap.add_argument("--h", type=float, default=1e-3)
    ap.add_argument("--part", default=None, help="i/k: run only every k-th point from i")
    a = ap.parse_args()
    wp.config.quiet = True
    if a.what == "one":
        t0 = time.time()
        w, z = run(a.kind, a.n, a.h, arm=a.arm)
        w0 = strip.omega_continuum()
        print(f"{a.kind} {a.arm} n {a.n} h {a.h * 1e3:g} ms: omega/omega0 {w / w0:.6f} zeta {z:.6f} ({time.time() - t0:.1f} s)")
    else:
        ns = sorted(map(int, a.ns.split(","))) if a.ns else sorted(NS)
        pts = [(k, n, h) for n in ns for k in a.kinds.split(",") for h in sorted(HS, reverse=True)]   # quick first
        if a.part:
            i, k = map(int, a.part.split("/"))
            pts = pts[i::k]
        for p in pts:
            point(*p, arm=a.arm)

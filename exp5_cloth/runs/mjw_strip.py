"""Step 0a, the pilot's clamped strip, in MuJoCo Warp 4.0.0 (float32).

strip.py's run, stepped by MJWarp instead of MuJoCo: the same MJCF (mjcloth.xml, rho_A, D and Y times
strip.SCALE), the same start (the cantilever's first mode as a velocity, tip 1e-5 m), the same reading (the
motion projected on the mode, C.measure).  Arms: "both", flex `discrete` with the elastic membrane (elastic2d
"both"); "bend", `discrete` with edge equalities for the stretch (elastic2d "bend"); "euler", the elastic membrane
under the integrator Euler, without the flex's damping (with the pilot's, zeta 0.05, strip.run diverges at half the
limit), h a fraction of its limit 2 / w_max; "lattice", `discrete` on dof="trilinear" (mjcloth: two layers of
nodes, no damping of the bending).  The fit of (D*, zeta*) is C.fit, as run_flow.py does it; "euler" and "lattice"
have no damping parameter, so D* is fitted to the frequency alone and the damping read.  The theory is
strip_theory: S(dx) from the mesh's own modes (results/flow_mj/strip_S.json), the lattice's D* from its own
(strip_S_lattice.json), T(h) from backward Euler, symplectic Euler, or for the lattice the two mixed (T_lattice).

  python runs/mjw_strip.py one --kind alternating --n 10 --h 1e-3 [--arm bend] [--engine mj]   # one nominal run
  python runs/mjw_strip.py flow [--arm bend] [--part 0/2]      # results/flow_mjw/strip_*.json
  python runs/mjw_strip.py flow --arm euler --engine mj        # h = EULER_FRACTIONS of the limit, MuJoCo (float64)
  python runs/mjw_strip.py flow --arm euler --ns 5,10,20 --hs 0.9      # MJWarp, at 0.9 of the limit
  python runs/mjw_strip.py flow --arm lattice --engine mj --ns 5 --hs 2e-2,1e-2,5e-3,2e-3,1e-3,5e-4,2e-4,1e-4
  python runs/mjw_strip.py flow --arm lattice --engine mj --ns 10 --hs 5e-3,2e-3,1e-3,5e-4,2e-4,1e-4
  python runs/mjw_strip.py flow --arm lattice --engine mj --ns 20 --hs 1e-3,5e-4      # each mesh under its limit
"""

import argparse
import json
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))          # exp5_cloth, for its packages

from theory import common as C  # noqa: E402
from engines import mjcloth  # noqa: E402
from engines import strip  # noqa: E402
from engines.mjwarp import Engine  # noqa: E402
from theory import linear  # noqa: E402
from theory import strip_theory  # noqa: E402

OUT = C.RESULTS / "flow_mjw"
HS = (1e-3, 2e-3, 5e-3, 1e-2)
NS = (5, 10, 20, 40)
EULER_FRACTIONS = (0.9, 0.5, 0.25)      # of Euler's limit 2 / w_max
FILES = {"both": "discrete", "bend": "edge", "euler": "euler", "lattice": "trilinear"}


def model(kind, n, h, D_ratio=1.0, zeta=C.ZETA0, mode=0, arm="both"):
    """(the model, the mesh's points, the z dofs of every vertex (N, layers): one layer, or a lattice's two)."""
    w0 = strip.omega_continuum(mode)
    if arm == "lattice":
        assert kind == "alternating"
        m, pts, q, _ = strip_theory.lattice_strip(n, D_ratio, strip.SCALE, h=h, integrator="discrete")
        return m, pts, q[:, :, 2]
    pts, tris, dx = strip.mesh(kind, n)
    t_, E = C.thickness_and_E(C.D0 * D_ratio * strip.SCALE, C.Y0 * strip.SCALE)
    pins = np.where(pts[:, 0] <= 1e-12)[0]
    how = {"both": dict(elastic2d="both", integrator="discrete", beta=2 * zeta / w0),
           "bend": dict(elastic2d="bend", edge_equality=True, integrator="discrete", beta=2 * zeta / w0),
           "euler": dict(elastic2d="both", integrator="Euler", flags=mjcloth.EULER_FLAGS, extra_option='solver="CG"')}[arm]
    m = mjcloth.build(pts, tris, rho_a=C.RHO_A * strip.SCALE, E=E, nu=C.NU, t=t_, h=h, pins=pins,
                      area=(strip.L + dx) * strip.W, **how)
    return m, pts, mjcloth.vertex_dofs(m, len(pts))[0][:, 2:3]


def euler_limit(kind, n, D_ratio):
    """Euler's stability limit 2 / w_max (s) on the strip's mesh at this rigidity."""
    m, _, _ = model(kind, n, 1e-6, D_ratio, arm="euler")
    return 2 / linear.w_max(m, mujoco.MjData(m))


def run(kind, n, h, D_ratio=1.0, zeta=C.ZETA0, mode=0, opt=None, arm="both", engine="mjw"):
    """(omega, zeta) of the strip's mode; nan if it diverged.  engine: "mjw", MJWarp (float32), or "mj", MuJoCo
    (float64).  opt: MJWarp solver options to override after put_model, e.g. {"tolerance": 1e-10,
    "ls_tolerance": 1e-6, "iterations": 100}."""
    m, pts, zq = model(kind, n, h, D_ratio, zeta, mode, arm)
    w0 = strip.omega_continuum(mode)
    d = mujoco.MjData(m)
    free = zq[:, 0] >= 0
    shape = strip.phi(pts[free, 0], mode)
    shape /= strip.phi(np.array([strip.L]), mode)[0]
    for layer in range(zq.shape[1]):
        d.qvel[zq[free, layer]] = strip.U_TIP * w0 * shape
    mass = sum(m.body_mass[m.dof_bodyid[zq[free, layer]]] for layer in range(zq.shape[1]))
    wts = mass * shape / np.sum(mass * shape * shape) / zq.shape[1]
    e = Engine(engine, m, d)
    if engine == "mjw":
        import warp as wp
        for k, val in (opt or {}).items():   # put_model raises the tolerance to 1e-6 (io.py); arrays are per world
            a = getattr(e.mw.opt, k)
            if isinstance(a, wp.array):
                a.fill_(val)
            else:
                setattr(e.mw.opt, k, val)
    n_steps = int(round(strip.N_PERIODS * 2 * np.pi / w0 / h))
    every = max(1, n_steps // strip.N_SAMPLES)
    ts, qs = [], []
    for k in range(n_steps // every):
        e.steps(every)              # MJWarp: the first call steps plainly (it compiles), the later ones launch a graph
        qp = e.qpos()
        ts.append((k + 1) * every * h)
        qs.append(float(wts @ qp[zq[free]].sum(1)))
        if not np.isfinite(qs[-1]) or abs(qs[-1]) > 1e3 * strip.U_TIP:
            return np.nan, np.nan
    return C.measure(np.array(ts), np.array(qs), w0, zeta if arm in ("both", "bend") else 0.01)


def theory(kind, n, h, arm):
    """(D* / D, zeta* or the scheme's own damping) of the theory.  The lattice: the D* of its own modes, times the
    factor of its step, the faces implicit and the bending explicit (strip_theory.T_lattice)."""
    if arm == "lattice":
        row = json.loads((C.RESULTS / "flow_mj" / "strip_S_lattice.json").read_text())[f"n{n}"]
        return row[0] * strip_theory.T_lattice(h, row[4]), 0.0
    S = json.loads((C.RESULTS / "flow_mj" / "strip_S.json").read_text())[f"{kind}_n{n}"][0]
    if arm == "euler":
        return S * strip_theory.T_euler(h), 0.0
    e, z = strip_theory.T(h)
    return S * e, z


def point(kind, n, h, arm="both", engine="mjw", fraction=None):
    """One fit, one file.  fraction: for "euler", h as this fraction of the limit at the theory's D*."""
    if arm == "euler":
        limit = euler_limit(kind, n, theory(kind, n, 0.0, arm)[0])
        h = fraction * limit
        name = f"strip_{kind}_euler_n{n}_f{fraction:g}"
    else:
        name = f"strip_{kind}_{FILES[arm]}_n{n}_h{h * 1e3:g}ms"
    path = OUT / (name + ("" if engine == "mjw" else f"_{engine}") + ".json")
    if path.exists():
        return
    w0 = strip.omega_continuum()
    Dth, zth = theory(kind, n, h, arm)
    free_zeta = arm in ("both", "bend")
    t0 = time.time()
    w_n, z_n = run(kind, n, h, arm=arm, engine=engine)
    nominal_wall = time.time() - t0
    Dr, Z, misfit, nfev = C.fit(lambda dr, zz: run(kind, n, h, D_ratio=dr, zeta=zz, arm=arm, engine=engine), w0,
                                C.ZETA0, starts=((np.log(Dth), zth),), diff_step=1e-3, zeta_free=free_zeta)
    rec = dict(kind=kind, arm=arm, integrator="Euler" if arm == "euler" else "discrete", n=n, dx=strip.L / n, h=h,
               omega0=w0, zeta0=C.ZETA0 if free_zeta else 0.0, D_ratio=Dr, zeta_star=Z, misfit=misfit, nfev=nfev,
               theory_D_ratio=Dth, theory_zeta=zth, nominal_omega=w_n / w0, nominal_zeta=z_n,
               nominal_wall=nominal_wall, wall=time.time() - t0, engine=engine)
    if arm == "euler":
        rec |= dict(h_limit=limit, h_fraction=fraction)
    if engine == "mjw":
        import warp as wp
        rec["device"] = str(wp.get_device())
    OUT.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rec, indent=1))
    print(path.name, {k: round(float(v), 6) for k, v in rec.items() if k in ("h", "D_ratio", "theory_D_ratio", "zeta_star",
                                                                             "theory_zeta", "misfit", "wall")}, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["one", "flow"])
    ap.add_argument("--kind", default="alternating")
    ap.add_argument("--kinds", default="alternating")
    ap.add_argument("--arm", default="both", choices=list(FILES))
    ap.add_argument("--engine", default="mjw", choices=["mjw", "mj"])
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--ns", default=None, help="the meshes of the flow (default 5,10,20,40)")
    ap.add_argument("--h", type=float, default=1e-3)
    ap.add_argument("--hs", default=None, help="the steps of the flow, s (default 1e-3,2e-3,5e-3,1e-2); Euler: fractions")
    ap.add_argument("--part", default=None, help="i/k: run only every k-th point from i")
    a = ap.parse_args()
    if a.engine == "mjw":
        import warp as wp
        wp.config.quiet = True
    if a.what == "one":
        t0 = time.time()
        h = a.h if a.arm != "euler" else a.h * euler_limit(a.kind, a.n, 1.0)      # --h: the fraction of the limit
        w, z = run(a.kind, a.n, h, arm=a.arm, engine=a.engine)
        w0 = strip.omega_continuum()
        print(f"{a.kind} {a.arm} n {a.n} h {h * 1e3:g} ms: omega/omega0 {w / w0:.6f} zeta {z:.6f} ({time.time() - t0:.1f} s)")
    else:
        ns = sorted(map(int, a.ns.split(","))) if a.ns else sorted(NS)
        hs = sorted(map(float, a.hs.split(",")), reverse=True) if a.hs else sorted(HS, reverse=True)   # quick first
        steps = (hs if a.hs else EULER_FRACTIONS) if a.arm == "euler" else hs      # Euler: fractions of its limit
        pts = [(k, n, h) for n in ns for k in a.kinds.split(",") for h in steps]
        if a.part:
            i, k = map(int, a.part.split("/"))
            pts = pts[i::k]
        for kind, n, h in pts:
            if a.arm == "euler":
                point(kind, n, None, a.arm, a.engine, fraction=h)
            else:
                point(kind, n, h, a.arm, a.engine)

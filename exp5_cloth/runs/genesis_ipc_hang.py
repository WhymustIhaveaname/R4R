"""Step 0a, the hanging sheet, in Genesis's FEM.Cloth through libuipc (genesis_ipc_cloth.py).

hang.py's test: L = 0.4 m tall, W = 0.2 m wide, in the x-y plane, gravity -y, the top row fixed,
no bending (bending_stiffness None: Genesis then applies no DiscreteShellBending), rho_A and Y0.

libuipc has no damping, so the sheet settles by backward Euler itself: SETTLE_STEPS steps of
SETTLE_H = 1 s, where every mode is damped by 1 / sqrt(1 + (omega h)^2) per step, from the flat
rest shape.  The settled positions then start the measured run (written into the libuipc
geometry; the rest shape stays flat), with the out-of-plane velocity of the chain's mode n,
uniform across the width; its z motion is projected on the mode with libuipc's masses.

  python runs/genesis_ipc_hang.py check
  python runs/genesis_ipc_hang.py flow [kind]       # JSON in results/genesis_ipc/hang_<kind>.json
  python runs/genesis_ipc_hang.py flow_discrete [kind]   # started in the discrete chain's mode
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))          # exp5_cloth, for its packages

from theory import common as C  # noqa: E402
from engines import hang  # noqa: E402
from theory import meshes  # noqa: E402
from engines import genesis_ipc_cloth as G  # noqa: E402
from theory import genesis_ipc_linear as GL  # noqa: E402

DXS = (0.08, 0.04, 0.02, 0.01)
HS = (1e-3, 2e-3, 5e-3, 1e-2, 2e-2)
MODES = (0, 1, 2)
SETTLE_H = 1.0
SETTLE_STEPS = 30
OUT = C.RESULTS / "genesis_ipc"
MEMBRANE = "exact"
# the settle is a static solve; it needs a tolerance far below the sag (1e-4 m)
SETTLE_TOL = dict(newton_tolerance=1e-10, newton_semi_implicit_enable=False, linear_system_tolerance=1e-10)

_SETTLED = {}


def mesh(kind, n):
    dx = hang.L / n
    pts, tris = meshes.make(kind, hang.W, hang.L, max(1, int(round(hang.W / dx))), n)
    return pts, tris, dx


def settle(kind, n, membrane=MEMBRANE):
    key = (kind, n, membrane)
    if key in _SETTLED:
        return _SETTLED[key]
    pts, tris, dx = mesh(kind, n)
    fixed = pts[:, 1] >= hang.L - 1e-12
    mat = G.material(C.D0, C.Y0, C.RHO_A, membrane=membrane, bending=False)
    scene, ent, masses = G.build(pts, tris, SETTLE_H, mat, fixed, gravity=(0, -C.G, 0), tol=SETTLE_TOL)
    try:
        xs = []
        for _ in range(SETTLE_STEPS):
            scene.step()
            xs.append(ent.get_verts_pos().reshape(-1, 3).cpu().numpy().copy())
        st = scene.sim.coupler._ipc_engine.frame_stats()
    finally:
        G.release(scene)
    x = xs[-1]
    info = dict(last_step_max=float(np.abs(xs[-1] - xs[-2]).max()), max_abs_z=float(np.abs(x[:, 2]).max()),
                sag=float(pts[:, 1].min() - x[:, 1].min()), sag_pred=C.RHO_A * C.G * hang.L**2 / (2 * C.Y0),
                last_frame_newton=st.get("newton_iterations"), last_frame_converged=st.get("converged"))
    _SETTLED[key] = (x, masses, info)
    return _SETTLED[key]


def run(kind, n, h, mode=0, amp=hang.U_AMP, membrane=MEMBRANE, tol=None, n_periods=hang.N_PERIODS,
        return_series=False, start="continuum"):
    """start: "continuum", hang.py's J0 shape (as asked), or "discrete", the mode of the discrete
    chain (genesis_ipc_linear.chain_modes, rows lumped as libuipc lumps them), which excites far
    less of the other modes on a coarse mesh."""
    pts, tris, dx = mesh(kind, n)
    x_set, _, sinfo = settle(kind, n, membrane)
    fixed = pts[:, 1] >= hang.L - 1e-12
    w0 = hang.omega_continuum(mode)
    y = x_set[:, 1]
    s = y - y[~fixed].min()
    if start == "continuum":
        phi = hang.shape(s * hang.L / s[~fixed].max(), mode)
    elif start == "discrete":
        _, V = GL.chain_modes(n, hang.L, C.G, k=3, vectors=True)
        v = V[:, mode] / V[0, mode]
        rows = np.round(pts[:, 1] / dx).astype(int)
        phi = np.where(rows < n, v[np.minimum(rows, n - 1)], 0.0)
    else:
        raise ValueError(start)
    phi[fixed] = 0.0
    vel = np.zeros_like(pts)
    vel[:, 2] = amp * w0 * phi
    pos = x_set.copy()
    pos[:, 2] = 0.0
    mat = G.material(C.D0, C.Y0, C.RHO_A, membrane=membrane, bending=False)
    scene, ent, masses = G.build(pts, tris, h, mat, fixed, velocity=vel, position=pos, gravity=(0, -C.G, 0),
                                 tol=tol)
    try:
        wts = masses * phi / np.sum(masses * phi * phi)
        n_steps = int(round(n_periods * 2 * np.pi / w0 / h))
        every = max(1, n_steps // hang.N_SAMPLES)
        steps, q, rest, speed = G.rollout(scene, ent, n_steps, every, wts, pos, shape=phi, h=h)
    finally:
        G.release(scene)
    out = dict(kind=kind, n=n, dx=dx, h=h, mode=mode + 1, amp=amp, membrane=membrane, speed=speed,
               n_vertices=len(pts), settle=sinfo, start=start)
    if q is None:
        out.update(omega=np.nan, zeta=np.nan, skipped=True)
        print(f"skipped: {speed:.4f}x real time", flush=True)
        return out
    w, z = C.measure(steps * h, q, w0, 0.01)
    w_s = G.be_inverse(h, w)
    chain = GL.chain_modes(n, hang.L, C.G, k=3)[mode]
    out.update(omega=w, zeta=z, omega_ratio=w / w0, omega_s=w_s, S_omega=w_s / w0,
               zeta_from_omega_s=G.be_map(h, w_s)[1], chain_S_omega=chain / w0,
               chain_pred=dict(zip(("omega_ratio", "zeta"), (G.be_map(h, chain)[0] / w0, G.be_map(h, chain)[1]))),
               rest_over_amp=float(np.nanmax(rest) / amp))
    if return_series:
        out.update(t=steps * h, q=q, masses=masses)
    return out


def check():
    for kind, n, h, mode, mem in [("grid", 5, 1e-2, 0, "exact"), ("grid", 10, 1e-2, 0, "exact"),
                                  ("grid", 10, 1e-2, 0, "thin"), ("grid", 10, 1e-3, 0, "exact")]:
        t0 = time.time()
        r = run(kind, n, h, mode, membrane=mem)
        print(f"{kind} n {n} h {h * 1e3:g} ms mode {mode + 1} {mem}: omega/omega0 {r['omega_ratio']:.6f}  zeta "
              f"{r['zeta']:.6f}  S_omega {r['S_omega']:.6f} (chain {r['chain_S_omega']:.6f})  zeta from S "
              f"{r['zeta_from_omega_s']:.6f}  rest/amp {r['rest_over_amp']:.2e}  speed {r['speed']:.3f}x  "
              f"settle {r['settle']}  ({time.time() - t0:.0f} s)", flush=True)


def flow(kind, path=None, start="continuum"):
    OUT.mkdir(parents=True, exist_ok=True)
    suffix = "" if start == "continuum" else f"_{start}"
    path = OUT / f"hang_{kind}{suffix}.json" if path is None else path
    res = json.loads(path.read_text()) if path.exists() else {}
    for dx in DXS:
        n = int(round(hang.L / dx))
        for mode in MODES:
            for h in HS:
                key = f"dx={dx:g} h={h:g} mode={mode + 1}"
                if key in res:
                    continue
                t0 = time.time()
                r = run(kind, n, h, mode, start=start)
                r["wall"] = time.time() - t0
                r["tol"] = G.TOL
                res[key] = r
                path.write_text(json.dumps(res, indent=1, default=float))
                if r.get("skipped"):
                    print(f"{kind} {key}: skipped ({r['speed']:.4f}x real time)", flush=True)
                else:
                    print(f"{kind} {key}: w/w0 {r['omega_ratio']:.5f} zeta {r['zeta']:.5f}  S_omega "
                          f"{r['S_omega']:.5f} (chain {r['chain_S_omega']:.5f})  zeta(BE, S) "
                          f"{r['zeta_from_omega_s']:.5f}  rest/amp {r['rest_over_amp']:.1e}  speed {r['speed']:.3f}x "
                          f"{r['wall']:.0f} s", flush=True)
    return res


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "check"
    if cmd == "check":
        check()
    elif cmd == "flow":
        for kind in sys.argv[2:] or ["grid"]:
            flow(kind)
    elif cmd == "flow_discrete":
        for kind in sys.argv[2:] or ["grid"]:
            flow(kind, start="discrete")

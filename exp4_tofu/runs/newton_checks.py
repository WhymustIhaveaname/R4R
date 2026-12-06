"""Newton's settings on the free block: what the defaults and each of the arm's choices change.

The free block of run_flow (engines/newton_mpm.NwBlock) at E and the tofu's damping time, its mode's
frequency and damping ratio read as run_flow reads them, under the arm's settings (newton_mpm:
Q1d, CR, tolerance 1e-9, 250 iterations, residual strain carried, APIC) and with one of them
changed, at a few (dx, h); the linearized step (newton_mpm_linear) for the strain bases, and their
modes (the target and the lowest above zero energy).  Then the outer CUDA graph, in a subprocess:
the bare slab of the press (no sphere, no held particles), twenty captured steps each read, on 2.5 mm
cells without and with a temporary store, and on 2 mm cells with one.

  python runs/newton_checks.py            # results/nw_checks.json
"""

import sys
from pathlib import Path
import json
import os
import subprocess
import time

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))          # exp4_tofu, for its packages

from theory import common as c  # noqa: E402
from engines import newton_mpm as nm  # noqa: E402

POINTS = ((0.01, 1e-3), (0.005, 0.25e-3), (0.002, 5e-3))
VARIANTS = {                                  # name: Scene keyword overrides
    "arm": {},
    "tolerance 1e-4 (default)": {"tolerance": 1e-4},
    "tolerance 1e-6": {"tolerance": 1e-6},
    "Gauss-Seidel (default), tolerance 1e-9": {"solver": "gs"},
    "Gauss-Seidel, tolerance 1e-9, 1000 iterations": {"solver": "gs", "max_iterations": 1000},
    "Gauss-Seidel, tolerance 1e-4 (both defaults)": {"solver": "gs", "tolerance": 1e-4},
    "strain basis P0 (default)": {"strain_basis": "P0"},
    "strain basis P1d": {"strain_basis": "P1d"},
    "residual strain not carried (default)": {"config": {"carry_residual_strain": "none"}},
    "PIC transfer": {"config": {"transfer_scheme": "pic"}},
    "air drag 0 (default 1)": {"config": {"air_drag": 0.0}},
    "solver settings at their defaults (P0, Gauss-Seidel, 1e-4, no residual strain)": {"solver": "gs", "tolerance": 1e-4, "strain_basis": "P0",
                     "config": {"carry_residual_strain": "none"}},
}
OUT = c.RESULTS / "nw_checks.json"

CAPTURE_SCRIPT = """
import sys, numpy as np
sys.path.insert(0, {root!r})
from engines import newton_mpm as nm
from theory import indentation as ind, common as c
nm.CAPTURE_MAX_PARTICLES = 10 ** 9            # capture whatever the size
dx = {dx}
lower = nm.aligned_lower(ind.SIDES, dx)
sim = nm.Scene(nm.lattice(lower, ind.SIDES, dx / 2), dx, 1e-3, c.E0, c.NU, c.RHO, temporary_store={store})
sim.start()
for _ in range(20):
    sim.step()
    top = float(sim.pos()[:, 2].max())
print("ok", top)
"""


def measure(dx, h, kw):
    import torch
    from engines.newton_mpm import NwBlock
    b = NwBlock("nw_mpm", dx, h, **kw)
    z0 = c.ZETA0
    b.modal(1.0, z0)                            # capture and warm up
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    w, z = b.measure(1.0, z0)
    torch.cuda.synchronize()
    wall = time.perf_counter() - t0
    return {"omega": w, "zeta": z, "rollout_wall_s": wall, "steps": int(b.steps[-1])}


def amplitude_check(dx=0.01, h=1e-3, scales=(0.1, 1.0, 10.0)):
    """The arm at E and d = 0 started at a tenth, once and ten times the amplitude, against the linearized
    step (independent of the amplitude): float32's share of the runs' departure."""
    import torch
    from engines.newton_mpm import NwBlock
    from theory import newton_mpm_linear as nl
    b = NwBlock("nw_mpm", dx, h)
    v0 = b.v0.copy()
    X, Xc = nl.block(dx)
    L = nl.LinearNewtonMPM(X, dx / 2, dx, basis=nm.STRAIN_BASIS)
    shape = c.mode_shape(Xc)
    w = c.modal_weights(shape, np.ones(len(Xc)))
    out = {"dx": dx, "h": h, "theory": dict(zip(("omega", "zeta"), c.measure(b.steps * h, L.simulate(
        c.E0, 0.0, h, v0, w, b.steps))))}
    for s in scales:
        b.v0 = s * v0
        t = b.steps * h
        q = b.modal(1.0, 0.0) / s                    # common.measure takes the amplitude of the start
        out[f"x{s:g}"] = dict(zip(("omega", "zeta"), c.measure(t, q)))
        torch.cuda.synchronize()
    return out


def sphere_sag(radius=0.0127):
    """How far inside the sphere the facets of Newton's sphere shape (its mesh) and of the arm's icosphere lie."""
    import newton
    out = {}
    for name, (v, f) in {"newton_sphere_shape": (lambda m: (np.asarray(m.vertices, float), np.asarray(m.indices)))(
                             newton.Mesh.create_sphere(radius, compute_normals=False, compute_uvs=False, compute_inertia=False)),
                         "icosphere_6": nm.icosphere(radius)}.items():
        t = np.asarray(v, float)[np.asarray(f).reshape(-1, 3)]
        n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        ok = np.linalg.norm(n, axis=1) > 1e-14
        n = n[ok] / np.linalg.norm(n[ok], axis=1)[:, None]
        out[name] = {"faces": int(len(t)), "deepest_facet_m": float(radius - np.abs((t[ok, 0] * n).sum(1)).min())}
    return out


def zero_modes(dx=0.01):
    """Per strain basis, the mixed stiffness's modes on the lumped masses (dense): how many below 1 rad/s,
    and the lowest above."""
    from scipy.linalg import eigh
    from theory import newton_mpm_linear as nl
    out = {}
    X, _ = nl.block(dx)
    for basis in ("P0", "P1d", "Q1d"):
        L = nl.LinearNewtonMPM(X, dx / 2, dx, basis=basis)
        w2 = eigh((c.E0 * L.K1).toarray(), np.diag(L.masses(0.0, 0.0)), eigvals_only=True)
        w = np.sqrt(np.abs(w2))
        out[basis] = {"below_1_rad_s": int(np.sum(w < 1.0)), "lowest_above": np.sort(w[w >= 1.0])[:6].tolist()}
    return {"dx": dx, "omega0": c.omega0(), "bases": out}


def theory(dx, h, basis):
    from theory import newton_mpm_linear as nl
    X, Xc = nl.block(dx)
    L = nl.LinearNewtonMPM(X, dx / 2, dx, basis=basis)
    shape = c.mode_shape(Xc)
    v0 = c.amplitude() * shape + c.seeded_noise(Xc, np.ones(len(Xc)))
    w = c.modal_weights(shape, np.ones(len(Xc)))
    steps = c.sample_steps(h)
    om, z = c.measure(steps * h, L.simulate(c.E0, c.damping_param("stiffness", c.ZETA0), h, v0, w, steps))
    return {"omega": om, "zeta": z}


def capture_check(store, dx=0.0025):
    """The bare slab of the press on cells of dx, twenty steps of one captured graph, each read."""
    root = str(Path(__file__).resolve().parents[1])
    p = subprocess.run([sys.executable, "-c", CAPTURE_SCRIPT.format(root=root, store=store, dx=dx)],
                       capture_output=True, text=True, timeout=1800)
    tail = [ln for ln in (p.stdout + p.stderr).splitlines() if ln.startswith("ok ") or "illegal" in ln]
    return {"dx": dx, "temporary_store": store, "returncode": p.returncode, "output": tail[-2:]}


def main():
    from theory import newton_mpm_linear as nl
    out = json.loads(OUT.read_text()) if OUT.exists() else {}
    out.setdefault("points", {})
    for dx, h in POINTS:
        key = f"{dx * 1e3:g} mm, {h * 1e3:g} ms"
        row = out["points"].setdefault(key, {"dx": dx, "h": h, "omega0": c.omega0(), "variants": {}, "theory": {}})
        for basis in ("Q1d", "P1d", "P0"):
            if basis not in row["theory"]:
                row["theory"][basis] = theory(dx, h, basis)
                print(key, "theory", basis, row["theory"][basis], flush=True)
        for name, kw in VARIANTS.items():
            if name in row["variants"]:
                continue
            row["variants"][name] = measure(dx, h, kw)
            print(key, name, row["variants"][name], flush=True)
            OUT.write_text(json.dumps(out, indent=1))
    for key in ("modal_5mm", "modal_3.333mm"):
        out.pop(key, None)
    # per basis and cell size: the target mode (the continuum's lowest, by overlap) and the lowest above zero
    out["modal"] = {b: {f"{dx * 1e3:.3f} mm": json.loads((c.CACHE / f"newton_mpm_S_{b}_{dx:.6f}.json").read_text())
                        for dx in (0.01, 0.005, 0.01 / 3) if nl.modal_S(dx, b)} for b in ("Q1d", "P1d", "P0")}
    out["zero_modes"] = zero_modes()
    out["sphere_sag"] = sphere_sag()
    out["amplitude"] = amplitude_check()
    print(out["amplitude"], flush=True)
    out["capture"] = [capture_check(False), capture_check(True), capture_check(True, 0.002)]
    print(out["capture"], flush=True)
    import torch
    out["gpu"] = torch.cuda.get_device_name()
    out["settings_of_the_arm"] = {"strain_basis": nm.STRAIN_BASIS, "solver": nm.SOLVER, "tolerance": nm.TOLERANCE,
                                  "max_iterations": nm.MAX_ITERATIONS, "collider_basis": nm.COLLIDER_BASIS}
    OUT.write_text(json.dumps(out, indent=1))
    print("wrote", OUT)


if __name__ == "__main__":
    main()

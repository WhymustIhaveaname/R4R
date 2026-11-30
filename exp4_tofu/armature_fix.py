"""The stored MPM and PBD sphere forces, corrected for Genesis's default armature (run once).

run_indent_particles read the force on the sphere as F = m (v_after - v_set) / h, m the sphere's
mass.  But Genesis gives a link of a single slide or hinge dof an armature, 0.1 by default, so the
sphere's inertia along z is m + 0.1 (the z entry of its mass matrix), and the coupler's push changes
its velocity by F h / (m + 0.1).  Every step resets the sphere, so the armature changes nothing else:
the stored forces are exactly (m + 0.1) / m too low.  This multiplies them by that factor, m each
file's own sphere (PBD's geom radius R - particle_size / 2 depends on dx), recomputes the errors
from the corrected forces, and leaves the independent numbers alone: MPM's section force, PBD's
bottom reaction, and the E* each Brookfield run was made at.  Each file gets "armature_corrected":
the factor, and a file that has it is skipped, as is one read with I (it says so in "force_read",
or is a batch of run_indent_position, whose sphere has no armature).

  python armature_fix.py
"""

import json

import common as c

ARMATURE = 0.1
PARTS = c.RESULTS / "indent_parts"


def mass(arm, dx):
    """The sphere's mass (kg) of the press runs of arm on cells of dx."""
    (p,) = PARTS.glob(f"{arm}_legacy_{dx * 1e3:.3f}mm_*us.json")
    return json.loads(p.read_text())["sphere_mass"]


def scaled(F, k):
    return None if F is None else [f * k for f in F] if isinstance(F, list) else F * k


def fix(path, edit, m):
    d = json.loads(path.read_text())
    if "armature_corrected" in d or "force_read" in d:       # corrected, or read with I
        return False
    k = (m + ARMATURE) / m
    edit(d, k)
    d["armature_corrected"] = k
    d["armature_note"] = (f"forces read as m dv / h, m = {m:.6g} kg, multiplied by (m + {ARMATURE}) / m: "
                          "Genesis's default armature on the sphere's slide joint (armature_fix.py)")
    path.write_text(json.dumps(d, indent=1, default=float))
    return True


def press(d, k):
    """A press row (indent_parts, gs_deep_*): the force and its error against the continuum."""
    if "force" in d:
        d["force"] = scaled(d["force"], k)
        if "reference" in d:
            d["relative_error"] = [f / r - 1 for f, r in zip(d["force"], d["reference"])]
    d["sphere_inertia_z"] = d["sphere_mass"] + ARMATURE
    d["force_read"] = "sphere: I (v_after - v_set) / h, I = sphere_inertia_z (corrected, armature_corrected)"


def brookfield_tofu(r, k):
    """A tofu of run_brookfield: the forces at E* and at E, their errors against the measurement."""
    for key in ("E_star", "E"):
        if f"F7_at_{key}" in r:
            r[f"F7_at_{key}"] *= k
            r[f"force_at_{key}"] = scaled(r[f"force_at_{key}"], k)
            r[f"error_at_{key}"] = r[f"F7_at_{key}"] / r["measured_N"] - 1


def pbd_fit(f, k):
    """A PBD compliance fit (brookfield_gs_pbd's "fitted", "fitted_quarter_hmax"): the ceiling, each
    tofu's F7 and error, every run's F7.  The compliance found is the one run, kept."""
    f["ceiling"]["F7"] *= k
    f["ceiling"]["force"] = scaled(f["ceiling"]["force"], k)
    if "ceiling_F7_all_jobs" in f:
        f["ceiling_F7_all_jobs"] = scaled(f["ceiling_F7_all_jobs"], k)
    for r in f["tofus"].values():
        fit_result(r, k)
    runs = f["runs"]
    for rr in (runs if isinstance(runs, list) else [x for v in runs.values() for x in v]):
        rr["F7"] *= k


def fit_result(r, k):
    if r.get("F7") is not None:
        r["F7"] *= k
        r["error"] = r["F7"] / r["measured_N"] - 1


def brookfield(d, k):
    d["F_run_7mm_E0"] *= k
    for r in d["tofus"].values():
        brookfield_tofu(r, k)
    for key in ("fitted", "fitted_quarter_hmax"):
        if key in d:
            pbd_fit(d[key], k)


def pbd_part(d, k):
    d["ceiling"]["F7"] *= k
    d["ceiling"]["force"] = scaled(d["ceiling"]["force"], k)
    fit_result(d["result"], k)
    for rr in d["runs"]:
        rr["F7"] *= k


def position(d, k):
    d["force"] = scaled(d["force"], k)


def read_check(d, k):
    d["sphere_read"] = scaled(d["sphere_read"], k)


def main():
    R = c.RESULTS
    jobs = [(p, press, json.loads(p.read_text())["sphere_mass"])
            for arm in ("gs_mpm", "gs_pbd") for p in sorted(PARTS.glob(f"{arm}_legacy_*.json"))]
    jobs += [(R / f"gs_deep_{a}_5mm.json", press, mass(f"gs_{a}", 0.005)) for a in ("mpm", "pbd")]
    jobs += [(R / f"brookfield_gs_{a}.json", brookfield, mass(f"gs_{a}", 0.005)) for a in ("mpm", "pbd")]
    jobs += [(p, pbd_part, mass("gs_pbd", 0.005)) for p in sorted((R / "brookfield_gs_pbd_parts").glob("*.json"))]
    for arm in ("gs_mpm", "gs_pbd"):
        for p in sorted((R / "indent_position").glob(f"{arm}_*.json")):
            r = json.loads(p.read_text())
            if "batch" not in r:         # a batch's sphere slides along x, y, z: no armature, read right
                jobs.append((p, position, mass(arm, r["dx"])))
    jobs.append((R / "indent_pbd_read_check_5mm.json", read_check, mass("gs_pbd", 0.005)))
    done = [p.relative_to(R) for p, edit, m in jobs if fix(p, edit, m)]
    print(f"corrected {len(done)} of {len(jobs)} files")


if __name__ == "__main__":
    main()

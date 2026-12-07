"""The pinch and the wipe (theory/grip.py) in MuJoCo 4.0.0: on the CPU (float64, "mj") or in MJWarp 4.0.0 (float32,
"mjw" with its default merging of a flex's contacts with one geom within 1 mm, "mjw0" with that tolerance at 0).

The cloth is the flex with `discrete` and the elastic membrane (README row 1), masses lumped by area, nu = 0, its
radius the rag's half thickness; the pads, the plate and the table are geoms.  The contact settings (SETTINGS), on the
flex's contacts and on the geoms alike:
  default        MuJoCo's: solref 0.02 s, solimp (0.9, 0.95, 1 mm), impratio 1, pyramidal cone
  d0.99, d0.999  solref's time constant at 2 h (inside the bound h^2 K I <= 1 that `discrete`'s refsafe keeps a contact
                 row to), solimp's d = 0.99 or 0.999 at every depth, impratio 1, pyramidal
  ..._ir         impratio 10 h / 1 ms (the creep's counterterm, NOTES 2026-11-28: keeps (1 - d) tau / (d impratio))
  ..._ell        the elliptic cone
  t10_ell        solref's time constant 10 ms (2 h if longer), d = 0.999, impratio 50 (the same (1 - d) tau / (d impratio)
                 as d0.999_ir at every h), elliptic: a softer contact against the chatter of the wipe
MuJoCo 4.0.0 refuses noslip with a flex under `discrete` ("PGS and noslip not yet supported with flex"); MJWarp has no
noslip under `discrete`.

pinch: the upper pad is a body on a slide joint along z, pressed by xfrc_applied; the pull by xfrc_applied on the
far edge's vertices.  wipe: the plate is a free body, its weight N_WIPE, driven by xfrc_applied (grip.pd_force).

  python runs/grip.py pinch --engine mj --setting d0.999_ir_ell --dx 5 --h 1 --test ramp     # one run
  python runs/grip.py wipe --engine mjw --setting default --dx 5 --h 1 --v 0.1
  python runs/grip.py grid --engine mj [--part 0/4] [--reverse]     # every run of grid(), into results/grip/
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
from theory import grip as GR  # noqa: E402
from theory.genesis_ipc_linear import vertex_masses  # noqa: E402
from engines import mjcloth  # noqa: E402
from engines.mjwarp import Engine  # noqa: E402

OUT = C.RESULTS / "grip"
R = C.RAG_RADIUS
SOLIMP_DEFAULT = (0.9, 0.95, 0.001, 0.5, 2)
SETTINGS = ("default", "d0.99", "d0.999", "d0.999_ir", "d0.999_ell", "d0.999_ir_ell", "t10_ell")
DXS = (10, 5, 2.5)                  # mm
HS = (0.5, 1, 2, 5)                 # ms
WIPE_DXS, WIPE_HS = (10, 5), (1, 2, 5)


def contact(setting, h):
    """(solref, solimp, impratio, cone) of a setting at step h (s)."""
    if setting == "default":
        return (0.02, 1.0), SOLIMP_DEFAULT, 1.0, "pyramidal"
    if setting == "t10_ell":                     # a slower contact, its creep kept by impratio (50 = 10 ms / 0.2 ms)
        return (max(0.01, 2 * h), 1.0), (0.999, 0.999, 0.001, 0.5, 2), 50.0 * max(0.01, 2 * h) / 0.01, "elliptic"
    d = float(setting.split("_")[0][1:])
    impratio = 10 * h / 1e-3 if "_ir" in setting else 1.0
    return (2 * h, 1.0), (d, d, 0.001, 0.5, 2), impratio, "elliptic" if setting.endswith("_ell") else "pyramidal"


def _sol(solref, solimp):
    return f'solref="{solref[0]:.8g} {solref[1]:.8g}" solimp="{" ".join(f"{v:.8g}" for v in solimp)}"'


def world(scene, dx, sol):
    """The scene's mesh and what the cloth touches: (pts, tris, the geoms' XML with the contact attributes sol, the
    friction on the cloth's own contacts, gravity)."""
    if scene == "pinch":
        pts, tris, *_ = GR.strip_mesh(dx)
        lx, ly, lz = (s / 2 for s in GR.PAD_SIZE)
        x0 = lx - (GR.PAD_SIZE[0] - GR.PAD)                          # the pads span x in [PAD - PAD_SIZE[0], PAD]
        xml = (f'<geom name="lower" type="box" size="{lx} {ly} {lz}" pos="{x0} 0 {-R - lz}" '
               f'friction="{GR.MU_PAD} 0 0" {sol}/>'
               f'<body name="upper" pos="{x0} 0 {R + lz}"><joint name="press" type="slide" axis="0 0 1"/>'
               f'<geom type="box" size="{lx} {ly} {lz}" mass="0.1" friction="{GR.MU_PAD} 0 0" {sol}/></body>')
        return pts, tris, xml, GR.MU_PAD, (0, 0, 0)
    pts, tris = GR.wipe_mesh(dx)
    px, py, pz = (s / 2 for s in GR.PLATE)
    xml = (f'<geom name="table" type="plane" size="1 1 0.01" pos="0 0 {-R}" friction="{GR.MU_TABLE} 0 0" '
           f'priority="1" {sol}/>'
           f'<body name="plate" pos="0 0 {R + pz}"><freejoint name="plate"/>'
           f'<geom type="box" size="{px} {py} {pz}" mass="{GR.plate_mass():.10g}" friction="{GR.MU_PLATE} 0 0" {sol}/>'
           f'</body>')
    return pts, tris, xml, GR.MU_TABLE, (0, 0, -C.G)


def build(scene, setting, dx, h):
    """The model, the mesh and the vertices' bodies."""
    solref, solimp, impratio, cone = contact(setting, h)
    sr = _sol(solref, solimp)
    t_, E = C.thickness_and_E(C.D0)
    opt = f'cone="{cone}" impratio="{impratio:.8g}" solver="Newton"'
    pts, tris, xml, mu, gravity = world(scene, dx, sr)
    con = f'<contact condim="3" friction="{mu} 0 0" {sr} selfcollide="none"/>'
    m = mjcloth.build(pts, tris, rho_a=C.RAG_RHO_A, E=E, nu=C.NU, t=t_, h=h, integrator="discrete",
                      elastic2d="both", gravity=gravity, contact=True, contact_xml=con, radius=R,
                      extra_world=xml, extra_option=opt)
    body = m.flex_vertbodyid[m.flex_vertadr[0]:m.flex_vertadr[0] + m.flex_vertnum[0]]
    m.body_mass[body] = vertex_masses(pts, tris, C.RAG_RHO_A)       # lumped by area (README, section 3)
    mujoco.mj_setConst(m, mujoco.MjData(m))
    return m, pts, tris, body


def engine(kind, m, d, n_tris):
    if kind.startswith("mjw"):
        return Engine("mjw", m, d, nconmax=8 * n_tris + 2000, njmax=32 * n_tris + 8000,
                      dedup_tolerance=0.0 if kind == "mjw0" else 1e-3)
    return Engine("mj", m, d)


def set_xfrc(e, xfrc):
    if e.kind == "mj":
        e.d.xfrc_applied[:] = xfrc
    else:
        e.dw.xfrc_applied.assign(xfrc[None].astype(np.float32))


def pinch(kind, setting, dx, h, test, trace_every=0.005, model=None):
    """One pinch test ("ramp", "creep", "creep20"; theory/grip.py).  The pull is set before every step it changes
    (xfrc_applied) and constant within it; the pinched end is read after every step once the ramp's pull is on (the
    holding force: the pull of the first step at whose end it has slipped HOLD_SLIP), and every trace_every
    otherwise.  model: (m, pts, tris, the vertices' bodies) built elsewhere (recipe.py's check), in place of build()'s."""
    m, pts, tris, body = model if model is not None else build("pinch", setting, dx, h)
    _, _, far, w, pinched = GR.strip_mesh(dx)
    d = mujoco.MjData(m)
    q, _ = mjcloth.vertex_dofs(m, len(pts))
    e = engine(kind, m, d, len(tris))
    up = m.body("upper").id
    z_adr = m.jnt_qposadr[m.joint("press").id]
    xfrc = np.zeros((m.nbody, 6))
    xfrc[up, 2] = -GR.N_PINCH
    every = max(1, int(round(trace_every / h)))
    n = int(round(GR.duration(test) / h))
    rows, base, depth, hold, T_set, out = [], None, None, None, None, False
    t0 = time.time()
    for s in range(n):
        T = GR.pull(s * h, test)
        if T != T_set:
            xfrc[body[far], 0] = T * w
            set_xfrc(e, xfrc)
            T_set = T
        e.steps(1)
        t = (s + 1) * h
        traced = (s + 1) % every == 0
        if not (traced or (test == "ramp" and base is not None and hold is None)):
            continue
        qpos = e.qpos()
        x = qpos[q[pinched, 0]].mean()
        if base is None or t <= GR.SQUEEZE + 1e-9:
            base = x                                         # the pinched end, where it was when the pull began
            depth = float(-qpos[z_adr])                      # the upper pad into the cloth's contact
        if test == "ramp" and hold is None and x - base > GR.HOLD_SLIP:
            hold = T / GR.coulomb_pinch()                    # the pull applied in this step
        if traced:
            rows.append((t, T, x - base, float(qpos[z_adr])))
        out = abs(x - base) > GR.SLIPPED_OUT
        if not np.isfinite(x) or out:
            break
    rows = np.array(rows)
    # the creep's speed is read only if the end stayed in the pinch; else the time it took to come out
    reading = (hold if test == "ramp" else None if out else GR.read_creep(rows[:, 0], rows[:, 2]))
    if test == "ramp" and hold is None:
        reading = float("nan")
    law = creep_law(m, e.d, GR.pull(GR.SQUEEZE, test)) if (kind == "mj" and test != "ramp" and not out
                                                           and contact(setting, h)[3] == "elliptic") else None
    return dict(scene="pinch", engine=kind, setting=setting, contact=contact(setting, h), dx=dx, h=h, test=test,
                reading=reading, resolution=GR.ramp_step(h) if test == "ramp" else None, creep_law=law,
                squeeze_depth=depth, wall=time.time() - t0, nvert=len(pts), slipped_out=bool(out),
                out_at=float(t) if out else None, trace=GR.trace(t=rows[:, 0], T=rows[:, 1], slip=rows[:, 2]))


def creep_law(m, d, T):
    """MuJoCo's soft friction at a steady creep (elliptic cone), from the rows of the step just taken: each friction
    row j pushes back with f_j = -(B_j / R_j) (J_j v) / (1 + h B_j), B its solref damping, R its regularizer (efc_KBIP,
    efc_R; under `discrete` mj_referenceConstraint divides the row's reference by 1 + h B + h^2 K I, and a friction
    row's R is the normal row's over impratio), so a pinched end sliding at v along x feels
    sum_j (B_j / R_j) (t_j . x)^2 v / (1 + h B_j), t_j the row's tangent, and creeps at v = T / that sum."""
    import mujoco as mj
    c = 0.0
    for i in range(d.ncon):
        adr = d.contact.efc_address[i]
        if adr < 0:
            continue
        frame = d.contact.frame[i].reshape(3, 3)
        for k in (1, 2):                                  # the two tangent rows after the normal
            j = adr + k
            assert d.efc_type[j] == mj.mjtConstraint.mjCNSTR_CONTACT_ELLIPTIC
            c += d.efc_KBIP[j, 1] / d.efc_R[j] * frame[k, 0] ** 2 / (1 + m.opt.timestep * d.efc_KBIP[j, 1])
    return float(T / c)


def wipe(kind, setting, dx, h, v, model=None):
    """One wipe at speed v.  model: (m, pts, tris, the vertices' bodies) built elsewhere (recipe.py's check builds it
    through recipe.contact and recipe.mujoco_cloth), in place of build()'s."""
    m, pts, tris, body = model if model is not None else build("wipe", setting, dx, h)
    d = mujoco.MjData(m)
    q, _ = mjcloth.vertex_dofs(m, len(pts))
    e = engine(kind, m, d, len(tris))
    plate = m.body("plate").id
    qa, va = m.jnt_qposadr[m.joint("plate").id], m.jnt_dofadr[m.joint("plate").id]
    cloth_mass = float(m.body_mass[body].sum())
    xfrc = np.zeros((m.nbody, 6))
    t, rows = 0.0, []
    t0 = time.time()
    n = int(np.ceil(GR.wipe_duration(v) / h))
    qpos, qvel = e.state()
    for i in range(n):
        xt = GR.target(t, v)
        vt = (GR.target(t + 1e-6, v) - xt) / 1e-6
        Fx = GR.pd_force(qpos[qa], qvel[va], xt, vt)
        Fy = GR.pd_force(qpos[qa + 1], qvel[va + 1], 0.0, 0.0)
        xfrc[plate, :2] = Fx, Fy
        set_xfrc(e, xfrc)
        e.steps(1)
        t += h
        qpos, qvel = e.state()
        rows.append((t, Fx, qpos[qa], qpos[q[:, 0]].mean(), qpos[qa + 2]))
        if not np.all(np.isfinite(rows[-1])):
            break
    rows = np.array(rows)
    out = dict(scene="wipe", engine=kind, setting=setting, contact=contact(setting, h), dx=dx, h=h, v=v,
               wall=time.time() - t0, nvert=len(pts), cloth_mass=cloth_mass, finite=bool(np.all(np.isfinite(rows))))
    if out["finite"]:
        out |= GR.read_wipe(*rows.T, v, cloth_mass, h)
        out["trace"] = GR.trace(t=rows[:, 0], F=rows[:, 1], lag=rows[:, 2] - rows[:, 3], z=rows[:, 4])
    return out


def name(r):
    s = f"{r['scene']}_{r['engine']}_{r['setting']}_dx{r['dx']:g}_h{r['h'] * 1e3:g}"
    return s + (f"_{r['test']}" if r["scene"] == "pinch" else f"_v{r['v'] * 100:g}")


def grid(kind):
    """Every (scene, setting, dx, h, test or v) of the grid for one engine."""
    out = [("pinch", s, dx, h, test) for s in SETTINGS for dx in DXS for h in HS for test in ("ramp", "creep")]
    out += [("wipe", s, dx, h, v) for s in ("default", "d0.999_ir_ell", "d0.999_ell", "t10_ell") for dx in WIPE_DXS
            for h in WIPE_HS for v in GR.WIPE_SPEEDS]
    if kind == "mjw0":                       # the merging off: the default and the two settings recipe.contact gives
        out = [o for o in out if o[1] in ("default", "d0.999_ir_ell", "t10_ell")]
    if kind in ("mj", "mjw0"):               # the slow creeps over 20 s, to see them reach their steady law
        slow = ("d0.999_ir_ell", "t10_ell") if kind == "mj" else ("t10_ell",)
        out += [("pinch", s, dx, h, "creep20") for s in slow for dx in DXS for h in HS]
    return out


def run_one(kind, scene, setting, dx_mm, h_ms, x):
    dx, h = dx_mm * 1e-3, h_ms * 1e-3
    probe = dict(scene=scene, engine=kind, setting=setting, dx=dx_mm, h=h, test=x, v=x)
    path = OUT / f"{name(probe)}.json"
    if path.exists():
        return
    try:
        r = pinch(kind, setting, dx, h, x) if scene == "pinch" else wipe(kind, setting, dx, h, x)
    except Exception as err:                 # recorded: a setting the engine does not run
        r = dict(scene=scene, engine=kind, setting=setting, h=h, test=x, v=x, failed=f"{type(err).__name__}: {err}"[:400])
    r["dx"] = dx_mm
    OUT.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(r, indent=1, default=float))
    print(path.stem, {k: v for k, v in r.items() if k in ("reading", "drag_over_coulomb", "slip_over_travel",
                                                       "normal_rms_over_N", "failed", "wall")}, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["pinch", "wipe", "grid"])
    ap.add_argument("--engine", default="mj", choices=["mj", "mjw", "mjw0"])
    ap.add_argument("--setting", default="d0.999_ir_ell", choices=SETTINGS)
    ap.add_argument("--dx", type=float, default=5.0, help="mm")
    ap.add_argument("--h", type=float, default=1.0, help="ms")
    ap.add_argument("--test", default="ramp", choices=["ramp", "creep", "creep20"])
    ap.add_argument("--v", type=float, default=0.1, help="m/s")
    ap.add_argument("--part", default="0/1")
    ap.add_argument("--reverse", action="store_true", help="grid: from the end (a second process meets the first)")
    a = ap.parse_args()
    if a.engine.startswith("mjw"):
        import warp as wp
        wp.config.quiet = True
    if a.what == "grid":
        i, parts = map(int, a.part.split("/"))
        for job in (reversed if a.reverse else list)(grid(a.engine)[i::parts]):
            run_one(a.engine, *job)
    elif a.what == "pinch":
        r = pinch(a.engine, a.setting, a.dx * 1e-3, a.h * 1e-3, a.test)
        print(json.dumps({k: v for k, v in r.items() if k != "trace"}))
    else:
        r = wipe(a.engine, a.setting, a.dx * 1e-3, a.h * 1e-3, a.v)
        print(json.dumps({k: v for k, v in r.items() if k != "trace"}))

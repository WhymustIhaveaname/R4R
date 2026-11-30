"""The three experiments of the plan as MuJoCo scenes: shake, pick and place, wipe.

Each scene has gravity, and a table where it needs one.  The rag is a flex on an alternating-
diagonal mesh, with elastic2d="both".  A hand moves it: the shaken cloth's corners follow the
tracked data; the pick's jaws and the wipe's hand are bodies welded to a mocap target that follows
a path, the upper jaw and the hand on a slide joint pushed by a motor.

`scene(name, h, n)` builds one; `run(name, ...)` steps it and calls back once a frame.
"""

from typing import Callable, NamedTuple

import numpy as np
import mujoco

import common as C
import hand_mesh
import meshes
import mjcloth
import shake

RHO_A = 0.2              # kg/m^2, a dish cloth
SIDE = 0.30              # m, the picked rag's side
RADIUS = 5e-4            # m, the flex's collision radius
MU_TABLE = 0.3           # cloth on a melamine or glass table (Petrik 2016, Truncyte 2006)
MU_PAD = 1.0             # cloth on silicone pads or skin (Herz and Kyosev 2024: 0.86 to 1.28)
N_PINCH = 2.0            # N, the jaws' squeeze
N_PALM = 5.0             # N, the hand's press
IMPRATIO = 30            # the creep's counterterm (2026-11-28): without it a pinched light cloth creeps out


class Scene(NamedTuple):
    m: mujoco.MjModel
    d: mujoco.MjData
    T: float                                         # s, the run, the loss window
    step: Callable[[mujoco.MjData, float], None]     # sets the controls for the step from t
    force: Callable[[mujoco.MjData], np.ndarray]     # the hand's force for the label, world frame


def smooth(s):
    """0 to 1 with zero velocity at both ends."""
    s = np.clip(s, 0, 1)
    return s * s * (3 - 2 * s)


def contact_attrs(h, tau=0.0):
    """A stiff contact: with MuJoCo's default a pinch goes through a light cloth (2026-11-28)."""
    return f'solref="{max(2 * h, tau)} 1" solimp="0.999 0.9999 0.001"'


def cloth_xml(pts, tris, h, rho_a=RHO_A, D=C.D0, extra_world="", selfcollide="none",
              radius=RADIUS, tau=0.0):
    t_, E = C.thickness_and_E(D)
    con = (f'<contact contype="1" conaffinity="3" condim="3" friction="{MU_TABLE} 0.005 0.0001" '
           f'selfcollide="{selfcollide}" {contact_attrs(h, tau)}/>')
    return mjcloth.xml(pts, tris, rho_a=rho_a, E=E, nu=C.NU, t=t_, h=h, integrator="discrete",
                       elastic2d="both", gravity=(0, 0, -C.G), contact=True, contact_xml=con,
                       radius=radius, extra_world=extra_world,
                       extra_option=f'impratio="{IMPRATIO}" cone="elliptic"')


# a plane: MuJoCo collides a plane with each vertex, a box with each triangle (thousands of contacts)
TABLE = ('<geom name="table" type="plane" size="0.6 0.6 0.01" pos="0.15 0.15 0" contype="2" '
         'conaffinity="0" friction="{mu} 0.005 0.0001" rgba="0.82 0.80 0.76 1" {attrs}/>')

# The hand is a body welded to a mocap target, not the mocap itself: MuJoCo gives a mocap body no
# velocity, so a mocap jaw or palm drags nothing by friction.
WELD = '<equality><weld body1="target" body2="hand" solref="0.01 1"/></equality>'


def weld_force(m, d):
    """The force the weld puts on the hand, world frame: what moves the hand along its path,
    the rag's friction plus the hand's inertia."""
    rows = np.where(d.efc_type == mujoco.mjtConstraint.mjCNSTR_EQUALITY)[0]
    return -d.efc_force[rows[:3]] if len(rows) >= 3 else np.zeros(3)


def contact_force(m, d):
    """The force the rag puts on the hand's geoms, world frame (sum over their contacts)."""
    hand_root = m.body("hand").id
    f = np.zeros(3)
    for i in range(d.ncon):
        c = d.contact[i]
        gs = [g for g in c.geom if g >= 0]
        if not gs or m.body_rootid[m.geom_bodyid[gs[0]]] != hand_root:
            continue
        f6 = np.zeros(6)
        mujoco.mj_contactForce(m, d, i, f6)
        fw = c.frame.reshape(3, 3).T @ f6[:3]
        f += fw if c.geom[1] >= 0 and c.geom[0] < 0 else -fw
    return f


# ---- 1. shake ----------------------------------------------------------------------------------

def shake_scene(h=1e-3, k=8):
    """Coltraro's polyester A2 on its hanger (shake.py), on the alternating mesh, 4k x 3k cells."""
    m, d, t_data, P, mid, _, _, _ = shake.build(k, h, kind="alternating")
    return Scene(m, d, float(t_data[-1]), lambda d, t: shake.drive(d, mid, t_data, P, t + h),
                 lambda d: np.zeros(3))


# ---- 2. pick up, carry, lay down ---------------------------------------------------------------

PICK_T = 9.0
LIFT = 0.45              # the rag hangs free from a corner: its diagonal is 42 cm


def pick_path(t):
    """The lower jaw's centre at time t, and whether the jaws close.  Lift 45 cm, hold, carry
    30 cm, hold, then lower while moving on 42 cm, so that the rag lies down along its length,
    and let go."""
    lower = smooth((t - 5.2) / 2.4)
    x = 0.01 + smooth((t - 2.9) / 1.5) * 0.30 + 0.42 * lower
    z = smooth((t - 0.6) / 1.6) * LIFT - (LIFT - 0.01) * lower + smooth((t - 7.9) / 0.6) * 0.10
    return np.array([x, 0.01, z]), 0.3 <= t < 7.7


def pick_scene(h=1e-3, n=30):
    """A rag flat on a table, its corner on the lower jaw of an open gripper; the upper jaw 3 mm
    above the cloth closes at a few cm/s."""
    pts, tris = meshes.make("alternating", SIDE, SIDE, n, n)
    pts = pts.copy()
    pts[:, 2] = RADIUS + 0.0012          # on the lower jaw's top at the corner; it settles onto the table elsewhere
    a = contact_attrs(h)
    jaw = (f'type="box" size="0.016 0.016 0.0015" contype="1" conaffinity="0" '
           f'friction="{MU_PAD} 0.005 0.0001" {a} rgba="0.25 0.35 0.65 0.9"')
    hand = f"""
<body name="target" mocap="true" pos="0.01 0.01 -0.0003"/>
<body name="hand" pos="0.01 0.01 -0.0003">
  <freejoint/>
  <geom name="lower" {jaw} mass="0.2"/>
  <body name="upper" pos="0 0 0.0065" gravcomp="1">
    <joint name="squeeze" type="slide" axis="0 0 1" range="-0.006 0.01" limited="true" damping="40"/>
    <geom name="upper" {jaw} mass="0.01"/>
  </body>
</body>"""
    xml = cloth_xml(pts, tris, h, extra_world=TABLE.format(mu=MU_TABLE, attrs=a) + hand, selfcollide="auto")
    xml = xml.replace("</worldbody>", "</worldbody>" + WELD + '<actuator><motor joint="squeeze" gear="1" '
                      'ctrlrange="-10 10" ctrllimited="true"/></actuator>')
    m = mujoco.MjModel.from_xml_string(xml)

    def step(d, t):
        d.mocap_pos[0], closed = pick_path(t)
        d.ctrl[0] = -N_PINCH if closed else (0.0 if t < 0.3 else 0.5)
    return Scene(m, mujoco.MjData(m), PICK_T, step, lambda d: weld_force(m, d))


# ---- 3. wipe -----------------------------------------------------------------------------------

WIPE_T = 12.1
FOLDED = 0.20            # m, a 40 x 40 cm rag folded in four
RAG_R = 0.0005           # m, half a layer's thickness: a 1 mm cotton cloth
RAG_TAU = 0.01           # s, the contact time constant of the rag (its give through its thickness),
                         # under the hand and on the table alike.  Stiffer (2h), or the hand's
                         # differing from the table's, and the hand chatters on the light rag from
                         # step to step (2 N) and the rag slips 10 to 30 % under it (2026-11-29)
GRIP = 0.8               # the hand's curl, in units of hand_mesh.CURL
PAD_H = 0.008            # m, the height of the hand's pads
PLASTER = [0.93, 0.92, 0.89, 1.0]


def wipe_path(t):
    """The centre of what the hand rests on, in the table's plane, and whether it presses.
    Two strokes of +-10 cm (4 s each), a circle of radius 5 cm, then the hand lifts."""
    if 0.5 <= t < 8.5:
        x, y = 0.10 * np.sin(2 * np.pi * (t - 0.5) / 4.0), 0.0
    elif 8.5 <= t < 11.6:
        s = 2 * np.pi * (t - 8.5) / 3.1
        x, y = 0.05 * np.sin(s), 0.05 * (1 - np.cos(s))
    else:
        x, y = 0.0, 0.0
    return np.array([x + FOLDED / 2, y + FOLDED / 2, 0.06]), t < 11.6


def _add_hand(spec, h, drop=0.006):
    """A plaster cast of a right hand in a light grip (hand_mesh.py), rigid, on the body "palm":
    the heel, thumb and fingertips `drop` below the body, the centre of what they rest on under
    it.  It touches the rag through the convex hulls of the palm and of each finger segment, and
    through a pad where a part rests on the table: the skin flattened into a patch half a
    millimetre deep (with the hulls alone the rag touches a point or two and slips 30 %), 8 mm
    tall so that no part of the rag gets pressed above it and lifted with the hand.  These
    contacts take the skin's friction and the rag's time constant (priority 1)."""
    verts, faces, parts = hand_mesh.hand(GRIP)
    spec.add_material(name="plaster", rgba=PLASTER, specular=0.15, shininess=0.2)
    spec.add_mesh(name="hand", uservert=verts.ravel().tolist(), userface=faces.ravel().tolist(),
                  smoothnormal=True)
    palm = spec.body("palm")
    pos = [0.0, 0.0, -drop]
    palm.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname="hand", material="plaster", pos=pos,
                  contype=0, conaffinity=0, density=0, group=1)
    touch = dict(density=0, group=3, rgba=[0, 0, 0, 0], contype=1, conaffinity=0, priority=1,
                 friction=[MU_PAD, 0.005, 0.0001], solref=[max(RAG_TAU, 2 * h), 1.0],
                 solimp=[0.999, 0.9999, 0.001, 0.5, 2.0])
    for i, p in enumerate(parts):
        spec.add_mesh(name=f"hull{i}", uservert=p.ravel().tolist())
        palm.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"hull{i}", pos=pos, **touch)
        if p[:, 2].min() < 0.002:
            q = p[p[:, 2] < p[:, 2].min() + 0.0025]
            c = (q[:, :2].min(0) + q[:, :2].max(0)) / 2
            half = np.maximum((q[:, :2].max(0) - q[:, :2].min(0)) / 2, 0.006)
            palm.add_geom(type=mujoco.mjtGeom.mjGEOM_ELLIPSOID, size=[*half, PAD_H / 2],
                          pos=[c[0], c[1], -drop - 0.0005 + PAD_H / 2], **touch)


def wipe_scene(h=1e-3, n=20):
    """A 40 x 40 cm rag folded in four on a table, n x n cells to the folded side (1 cm at
    n = 20); a hand above it, palm down, pressed by a motor on a slide joint.  The four layers
    are one sheet of the stack's thickness, four times a layer's density and bending stiffness
    (the layers bend each about its own middle); it misses the layers slipping on one another."""
    pts, tris = meshes.make("alternating", FOLDED, FOLDED, n, n)
    pts = pts.copy()
    pts[:, 2] = 4 * RAG_R
    a = contact_attrs(h, RAG_TAU)
    hand = f"""
<body name="target" mocap="true" pos="{FOLDED / 2} {FOLDED / 2} 0.06"/>
<body name="hand" pos="{FOLDED / 2} {FOLDED / 2} 0.06">
  <freejoint/>
  <geom type="sphere" size="0.01" mass="0.2" contype="0" conaffinity="0" rgba="0 0 0 0"/>
  <body name="palm" gravcomp="1">
    <joint name="press" type="slide" axis="0 0 1" range="-0.06 0.02" limited="true" damping="20"/>
    <geom type="sphere" size="0.005" mass="0.05" contype="0" conaffinity="0" rgba="0 0 0 0"/>
  </body>
</body>"""
    xml = cloth_xml(pts, tris, h, rho_a=4 * RHO_A, D=4 * C.D0, radius=4 * RAG_R, tau=RAG_TAU,
                    extra_world=TABLE.format(mu=MU_TABLE, attrs=a) + hand)
    xml = xml.replace("</worldbody>", "</worldbody>" + WELD + '<actuator><motor joint="press" gear="1" '
                      'ctrlrange="-20 20" ctrllimited="true"/></actuator>')
    spec = mujoco.MjSpec.from_string(xml)
    _add_hand(spec, h)
    m = spec.compile()

    def step(d, t):
        d.mocap_pos[0], press = wipe_path(t)
        d.ctrl[0] = -N_PALM if press else 3.0
    return Scene(m, mujoco.MjData(m), WIPE_T, step, lambda d: contact_force(m, d))


# ---- running -----------------------------------------------------------------------------------

def scene(name, h=1e-3, n=None):
    if name == "shake":
        return shake_scene(h, n or 8)
    if name == "pick":
        return pick_scene(h, n or 30)
    if name == "wipe":
        return wipe_scene(h, n or 20)
    raise ValueError(name)


def run(name, h=1e-3, n=None, fps=30, callback=None):
    """Step the scene over its loss window; once a frame, callback(m, d, t, f), f the hand's
    force averaged over the frame (the hand chatters on the light rag from step to step)."""
    s = scene(name, h, n)
    every = max(1, int(round(1 / fps / h)))
    acc, cnt = np.zeros(3), 0
    for k in range(int(round(s.T / h))):
        t = k * h
        s.step(s.d, t)
        mujoco.mj_step(s.m, s.d)
        acc += s.force(s.d)
        cnt += 1
        if callback is not None and k % every == 0:
            callback(s.m, s.d, t, acc / cnt)
            acc, cnt = np.zeros(3), 0
    return s

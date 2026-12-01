"""The experiments as videos: one run of each method, drawn alike whatever the engine.

The runs keep their frames in results/video/*.npz (runs/video_pilot.py, runs/video_mj.py; on a GPU, Genesis's
through the same scripts and engines/genesis_static.py ... --video): the triangles, the held vertices, every
frame's time and vertex positions.  Each is drawn in MuJoCo's renderer, the cloth a flex whose vertices are set
frame by frame, with the clamp, the table and the jaws, or the disc, around it; played at the pace of the simulated
time, the last frame held HOLD seconds.  The pilot's motion, well under a millimetre, is magnified (MOTION), the
factor in the title.

  python plots/video.py [gs_lift ...]       # results/video_{strip,sheet,lift,drape}_{mj_discrete,mj_edge,gs}.mp4
"""

import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

sys.path[:0] = [str(p) for p in Path(__file__).resolve().parents[1:3]]  # exp5_cloth (its packages), the repository (figures.py)

from theory import common as C  # noqa: E402
from theory.rag import DISC_R, DISC_TOP  # noqa: E402
from figures import gif_font  # noqa: E402

DATA = C.RESULTS / "video"
W, H = 960, 540
HOLD = 1.5             # s the last frame is held
METHODS = {"mj_membrane": ("mj_discrete", "MuJoCo, flex discrete"), "mj_edge": ("mj_edge", "MuJoCo, flex edge equality"),
           "gs": ("gs", "Genesis FEM cloth, IPC coupler")}
KINDS = ("strip", "sheet", "lift", "drape")
TITLE = {"strip": "the pilot's strip", "sheet": "the pilot's hanging sheet", "lift": "the lift", "drape": "the drape"}
MOTION = {"strip": 0.015, "sheet": 0.04}      # m: the largest displacement drawn
CAMERA = {   # lookat, distance, azimuth, elevation
    "strip": ((0.045, 0.02, 0.0), 0.13, 112.0, -14.0),
    "sheet": ((0.0, 0.0, 0.25), 0.72, 28.0, -6.0),
    "lift": ((0.075, 0.03, 0.005), 0.2, 95.0, -8.0),
    "drape": ((0.0, 0.0, 0.24), 0.62, 60.0, -22.0),
}
NORMAL = {"strip": 2, "sheet": 1, "lift": 2}  # the axis across the held cloth, along which the jaws close
RAG = "0.22 0.5 0.82 1"


def jaws(x, held, normal):
    """The two jaws' half sizes and centres on the held vertices x[held]: their extent and a margin, on either side."""
    lo, hi = x[held].min(0), x[held].max(0)
    half = (hi - lo) / 2 + 0.004
    half[normal] = 0.003
    c = (lo + hi) / 2
    off = np.zeros(3)
    off[normal] = 0.0042
    return half, c + off, c - off


def scene_xml(kind, x0, tris, held, table_z):
    """The cloth as a flex at its first frame's positions, and the rigid bodies, drawn only."""
    point = " ".join(f"{v:.6g}" for v in x0.ravel())
    element = " ".join(str(i) for i in tris.ravel())
    if kind == "drape":
        world = ('<geom type="plane" size="1 1 0.01" material="floor"/>'
                 f'<geom type="cylinder" size="{DISC_R} {DISC_TOP / 2}" pos="0 0 {DISC_TOP / 2}" material="disc"/>')
    else:
        size = " ".join(f"{v:.6g}" for v in jaws(x0, held, NORMAL[kind])[0])
        world = "".join(f'<body name="{j}" mocap="true"><geom type="box" size="{size}" material="jaw"/></body>'
                        for j in ("upper", "lower"))
        world += {"lift": f'<geom type="box" size="0.4 0.4 0.01" pos="0.15 0.15 {table_z - 0.01:.6g}" material="table"/>',
                  "strip": '<geom type="plane" size="1 1 0.01" pos="0 0 -0.04" material="floor"/>',
                  "sheet": '<geom type="plane" size="2 2 0.01" material="floor"/>'}[kind]
    return f"""<mujoco>
  <option gravity="0 0 0"><flag contact="disable"/></option>
  <visual><global offwidth="{W}" offheight="{H}"/><quality shadowsize="4096"/>
    <headlight ambient="0.35 0.35 0.35" diffuse="0.5 0.5 0.5"/></visual>
  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.97 0.97 0.96" rgb2="0.85 0.86 0.88" width="64" height="64"/>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.86 0.86 0.84" rgb2="0.8 0.8 0.78" width="256" height="256"/>
    <material name="floor" texture="grid" texrepeat="{2 if kind == 'strip' else 8} {2 if kind == 'strip' else 8}"/>
    <material name="table" rgba="0.78 0.72 0.62 1"/>
    <material name="disc" rgba="0.55 0.56 0.58 1"/>
    <material name="jaw" rgba="0.3 0.3 0.32 1"/>
  </asset>
  <worldbody>
    <light pos="0.3 -0.4 1.2" dir="-0.2 0.35 -1" diffuse="0.6 0.6 0.6" castshadow="true"/>
    {world}
    <flexcomp name="rag" type="direct" dim="2" radius="{0.0002 if kind == 'strip' else 0.0006}" rgba="{RAG}"
              point="{point}" element="{element}"/>
  </worldbody>
</mujoco>"""


def render(name):
    method, kind = name.rsplit("_", 1)
    tag, label = METHODS[method]
    run = np.load(DATA / f"{name}.npz")
    x, t, tris, held = run["x"].astype(float), run["t"], run["tris"], run["held"]
    dx = float(run["dx"]) if "dx" in run else C.RAG_SIDE / int(run["n"])
    title = f"{label}: {TITLE[kind]}, Δx = {dx * 1e3:g} mm"
    if kind in MOTION:                                     # the motion magnified about the first frame, at rest
        u = x - x[0]
        mag = float(f"{MOTION[kind] / np.abs(u).max():.2g}")
        x = x[0] + mag * u
        title += f", motion × {mag:g}"
    m = mujoco.MjModel.from_xml_string(scene_xml(kind, x[0], tris, held, float(run["table_z"]) if "table_z" in run else 0.0))
    d = mujoco.MjData(m)
    body = m.flex_vertbodyid[m.flex_vertadr[0]:m.flex_vertadr[0] + m.flex_vertnum[0]]
    adr = m.jnt_qposadr[m.body_jntadr[body]]                  # each vertex's three slides, x y z
    renderer = mujoco.Renderer(m, H, W)
    cam = mujoco.MjvCamera()
    (cam.lookat[:], cam.distance, cam.azimuth, cam.elevation) = CAMERA[kind]
    opt = mujoco.MjvOption()
    font, small = gif_font(26 if len(title) < 60 else 22), gif_font(22)
    fps = 1 / float(t[1] - t[0])
    out = C.RESULTS / f"video_{kind}_{tag}.mp4"
    ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                           "-r", f"{fps:g}", "-i", "-", "-pix_fmt", "yuv420p", "-c:v", "libx264", "-crf", "20",
                           "-movflags", "+faststart", str(out)], stdin=subprocess.PIPE)
    for i in range(len(t)):
        for a in range(3):
            d.qpos[adr + a] = x[i, :, a] - x[0, :, a]
        if kind != "drape":
            _, d.mocap_pos[0], d.mocap_pos[1] = jaws(x[i], held, NORMAL[kind])
        mujoco.mj_fwdPosition(m, d)
        renderer.update_scene(d, cam, opt)
        img = Image.fromarray(renderer.render())
        draw = ImageDraw.Draw(img)
        draw.text((24, 18), title, font=font, fill=(30, 30, 30))
        draw.text((W - 24, 56), f"t = {t[i]:.2f} s", font=small, fill=(60, 60, 60), anchor="ra")
        ff.stdin.write(img.tobytes())
    for _ in range(int(round(HOLD * fps))):                    # the cloth at rest a while longer
        ff.stdin.write(img.tobytes())
    ff.stdin.close()
    ff.wait()
    renderer.close()
    print("wrote", out, f"{len(t)} frames, {t[-1]:.1f} s")


if __name__ == "__main__":
    for name in sys.argv[1:] or [f"{m}_{k}" for k in KINDS for m in METHODS if (DATA / f"{m}_{k}.npz").exists()]:
        render(name)

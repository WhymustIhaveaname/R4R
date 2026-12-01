"""The three experiments as three videos, each with the three methods side by side, drawn alike.

The runs keep their frames in results/video/*.npz (runs/video_pilot.py, runs/video_mj.py; on a GPU, Genesis's
through the same scripts and engines/genesis_static.py ... --video): the triangles, the held vertices, every
frame's time and vertex positions.  Each is drawn in MuJoCo's renderer, the cloth a flex whose vertices are set
frame by frame, with the clamp, the table and the jaws, or the disc, around it.  The panels share one clock, each
showing its run's last frame from the time it ends; the last frame is held HOLD seconds.  The lift is no motion in
time but the equilibrium at each height of the jaws as they rise (its runs' "jaws"), PATH_DT a frame.  The pilot's motion, well
under a millimetre, is magnified (MOTION), by one factor for the three methods, given at the top.

  python plots/video.py [pilot lift drape]       # results/video_{pilot,lift,drape}.mp4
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
PW, PH, TOP = 640, 400, 52       # px: a panel, the strip of text over the panels
FPS, HOLD = 25, 1.5              # the video's frames per second; s the last frame is held
PATH_DT = 0.1                    # s a frame of the lift is shown: each an equilibrium, at one height of the jaws
METHODS = {"mj_membrane": "MuJoCo, flex discrete", "mj_edge": "MuJoCo, flex edge equality",
           "gs": "Genesis FEM cloth, IPC coupler"}
VIDEOS = {"pilot": ("strip", "sheet"), "lift": ("lift",), "drape": ("drape",)}      # a row of panels per kind
TITLE = {"strip": "the strip", "sheet": "the hanging sheet", "lift": "the lift", "drape": "the drape"}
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
  <visual><global offwidth="{PW}" offheight="{PH}"/><quality shadowsize="4096"/>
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


def panel(kind, x, t, tris, held, table_z, label):
    """One run's frames, drawn: (times, images)."""
    m = mujoco.MjModel.from_xml_string(scene_xml(kind, x[0], tris, held, table_z))
    d = mujoco.MjData(m)
    body = m.flex_vertbodyid[m.flex_vertadr[0]:m.flex_vertadr[0] + m.flex_vertnum[0]]
    adr = m.jnt_qposadr[m.body_jntadr[body]]                  # each vertex's three slides, x y z
    renderer = mujoco.Renderer(m, PH, PW)
    cam = mujoco.MjvCamera()
    (cam.lookat[:], cam.distance, cam.azimuth, cam.elevation) = CAMERA[kind]
    opt, font, images = mujoco.MjvOption(), gif_font(19), []
    for i in range(len(t)):
        for a in range(3):
            d.qpos[adr + a] = x[i, :, a] - x[0, :, a]
        if kind != "drape":
            _, d.mocap_pos[0], d.mocap_pos[1] = jaws(x[i], held, NORMAL[kind])
        mujoco.mj_fwdPosition(m, d)
        renderer.update_scene(d, cam, opt)
        img = Image.fromarray(renderer.render())
        ImageDraw.Draw(img).text((14, 10), label, font=font, fill=(30, 30, 30))
        images.append(np.asarray(img))
    renderer.close()
    return np.asarray(t), images


def row(kind):
    """The three methods' panels of one kind, and the text for it: (panels, text)."""
    runs = {mt: np.load(DATA / f"{mt}_{kind}.npz") for mt in METHODS}
    x = {mt: r["x"].astype(float) for mt, r in runs.items()}
    r0 = runs["gs"]
    dx = float(r0["dx"]) if "dx" in r0 else C.RAG_SIDE / int(r0["n"])
    text = f"Δx = {dx * 1e3:g} mm"
    if kind in MOTION:                                 # the motion magnified about the first frame, at rest
        mag = float(f"{MOTION[kind] / max(np.abs(v - v[0]).max() for v in x.values()):.2g}")
        x = {mt: v[0] + mag * (v - v[0]) for mt, v in x.items()}
        text += f", motion × {mag:g}"
    t = {mt: r["t"] if "t" in r else PATH_DT * np.arange(len(r["x"])) for mt, r in runs.items()}
    panels = [panel(kind, x[mt], t[mt], r["tris"], r["held"], float(r["table_z"]) if "table_z" in r else 0.0,
                    METHODS[mt]) for mt, r in runs.items()]
    return panels, text, r0["jaws"] if "jaws" in r0 else None


def video(name):
    rows = [row(kind) for kind in VIDEOS[name]]
    end = max(t[-1] for panels, _, _ in rows for t, _ in panels)
    text = ("The pilot: " + "; ".join(f"{TITLE[k]}, {txt}" for k, (_, txt, _) in zip(VIDEOS[name], rows))
            if len(rows) > 1 else f"The {name}, {rows[0][1]}")
    jaws = rows[0][2]
    if jaws is not None:
        text += ": the equilibrium at each height of the jaws"
    Wd, Hd = 3 * PW, TOP + len(rows) * PH
    out = C.RESULTS / f"video_{name}.mp4"
    ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{Wd}x{Hd}",
                           "-r", str(FPS), "-i", "-", "-pix_fmt", "yuv420p", "-c:v", "libx264", "-crf", "22",
                           "-movflags", "+faststart", str(out)], stdin=subprocess.PIPE)
    font, small = gif_font(26), gif_font(22)
    n = int(np.floor(end * FPS + 1e-9)) + 1
    for j in range(n + int(round(HOLD * FPS))):
        tau = min(j, n - 1) / FPS
        img = Image.new("RGB", (Wd, Hd), (246, 246, 244))
        for r, (panels, _, _) in enumerate(rows):
            for c, (t, images) in enumerate(panels):
                i = max(0, int(np.searchsorted(t, tau + 1e-9, "right")) - 1)
                img.paste(Image.fromarray(images[i]), (c * PW, TOP + r * PH))
        draw = ImageDraw.Draw(img)
        draw.text((18, 12), text, font=font, fill=(30, 30, 30))
        clock = (f"jaws {1e3 * jaws[min(int(tau / PATH_DT + 1e-9), len(jaws) - 1)]:.1f} mm up" if jaws is not None
                 else f"t = {tau:.2f} s")
        draw.text((Wd - 18, 14), clock, font=small, fill=(60, 60, 60), anchor="ra")
        ff.stdin.write(img.tobytes())
    ff.stdin.close()
    ff.wait()
    print("wrote", out, f"{end:.1f} s")


if __name__ == "__main__":
    for name in sys.argv[1:] or list(VIDEOS):
        video(name)

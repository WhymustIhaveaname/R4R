"""The lift and the drape as videos: one run of each method, drawn alike whatever the engine.

The runs keep their frames in results/video/*.npz (runs/video_mj.py; engines/genesis_static.py ... --video, on a
GPU): the triangles, the held vertices, every frame's time and vertex positions.  Each is drawn in MuJoCo's renderer,
the rag a flex whose vertices are set frame by frame, with the table and the jaws, or the disc, around it; played
at the pace of the simulated time, the last frame held HOLD seconds.

  python plots/video.py [mj_membrane_lift ...]       # results/video_{lift,drape}_{mj_discrete,mj_edge,gs}.mp4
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
from theory.rag import DISC_R, DISC_TOP, JAW  # noqa: E402
from figures import gif_font  # noqa: E402

DATA = C.RESULTS / "video"
W, H = 960, 540
HOLD = 1.5             # s the last frame is held
VIDEOS = {   # the run's file: (the video, the method)
    "mj_membrane_lift": ("video_lift_mj_discrete", "MuJoCo, flex discrete"),
    "mj_edge_lift": ("video_lift_mj_edge", "MuJoCo, flex edge equality"),
    "gs_lift": ("video_lift_gs", "Genesis FEM cloth, IPC coupler"),
    "mj_membrane_drape": ("video_drape_mj_discrete", "MuJoCo, flex discrete"),
    "mj_edge_drape": ("video_drape_mj_edge", "MuJoCo, flex edge equality"),
    "gs_drape": ("video_drape_gs", "Genesis FEM cloth, IPC coupler"),
}
RAG = "0.22 0.5 0.82 1"
CAMERA = {   # lookat, distance, azimuth, elevation
    "lift": ((0.075, 0.03, 0.005), 0.2, 95.0, -8.0),
    "drape": ((0.0, 0.0, 0.24), 0.62, 60.0, -22.0),
}


def scene_xml(kind, pts, tris, table_z):
    """The rag as a flex at its first frame's positions, and the rigid bodies, drawn only."""
    point = " ".join(f"{v:.6g}" for v in pts.ravel())
    element = " ".join(str(i) for i in tris.ravel())
    if kind == "lift":
        world = (f'<geom type="box" size="0.4 0.4 0.01" pos="0.15 0.15 {table_z - 0.01:.6g}" material="table"/>'
                 '<body name="upper" mocap="true"><geom type="box" size="0.02 0.165 0.003" material="jaw"/></body>'
                 '<body name="lower" mocap="true"><geom type="box" size="0.02 0.165 0.003" material="jaw"/></body>')
    else:
        world = ('<geom type="plane" size="1 1 0.01" material="floor"/>'
                 f'<geom type="cylinder" size="{DISC_R} {DISC_TOP / 2}" pos="0 0 {DISC_TOP / 2}" material="disc"/>')
    return f"""<mujoco>
  <option gravity="0 0 0"><flag contact="disable"/></option>
  <visual><global offwidth="{W}" offheight="{H}"/><quality shadowsize="4096"/>
    <headlight ambient="0.35 0.35 0.35" diffuse="0.5 0.5 0.5"/></visual>
  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.97 0.97 0.96" rgb2="0.85 0.86 0.88" width="64" height="64"/>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.86 0.86 0.84" rgb2="0.8 0.8 0.78" width="256" height="256"/>
    <material name="floor" texture="grid" texrepeat="8 8"/>
    <material name="table" rgba="0.78 0.72 0.62 1"/>
    <material name="disc" rgba="0.55 0.56 0.58 1"/>
    <material name="jaw" rgba="0.3 0.3 0.32 1"/>
  </asset>
  <worldbody>
    <light pos="0.3 -0.4 1.2" dir="-0.2 0.35 -1" diffuse="0.6 0.6 0.6" castshadow="true"/>
    {world}
    <flexcomp name="rag" type="direct" dim="2" radius="0.0006" rgba="{RAG}" point="{point}" element="{element}"/>
  </worldbody>
</mujoco>"""


def render(name):
    video, method = VIDEOS[name]
    run = np.load(DATA / f"{name}.npz")
    kind = "lift" if name.endswith("lift") else "drape"
    x, t, tris, held = run["x"].astype(float), run["t"], run["tris"], run["held"]
    table_z = float(run["table_z"]) if "table_z" in run else 0.0
    m = mujoco.MjModel.from_xml_string(scene_xml(kind, x[0], tris, table_z))
    d = mujoco.MjData(m)
    body = m.flex_vertbodyid[m.flex_vertadr[0]:m.flex_vertadr[0] + m.flex_vertnum[0]]
    adr = m.jnt_qposadr[m.body_jntadr[body]]                  # each vertex's three slides, x y z
    renderer = mujoco.Renderer(m, H, W)
    cam = mujoco.MjvCamera()
    (cam.lookat[:], cam.distance, cam.azimuth, cam.elevation) = CAMERA[kind]
    opt = mujoco.MjvOption()
    dx = C.RAG_SIDE / int(run["n"])
    title, font, small = f"{method}: the {kind}, Δx = {dx * 1e3:g} mm", gif_font(26), gif_font(22)
    fps = 1 / float(t[1] - t[0])
    out = C.RESULTS / f"{video}.mp4"
    ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                           "-r", f"{fps:g}", "-i", "-", "-pix_fmt", "yuv420p", "-c:v", "libx264", "-crf", "20",
                           "-movflags", "+faststart", str(out)], stdin=subprocess.PIPE)
    for i in range(len(t)):
        for a in range(3):
            d.qpos[adr + a] = x[i, :, a] - x[0, :, a]
        if kind == "lift":
            zc = float(x[i, held, 2].mean())
            y0 = float(x[i, :, 1].mean())
            d.mocap_pos[0] = (JAW / 2 - 0.004, y0, zc + 0.0042)
            d.mocap_pos[1] = (JAW / 2 - 0.004, y0, zc - 0.0042)
        mujoco.mj_fwdPosition(m, d)
        renderer.update_scene(d, cam, opt)
        img = Image.fromarray(renderer.render())
        draw = ImageDraw.Draw(img)
        draw.text((24, 18), title, font=font, fill=(30, 30, 30))
        draw.text((W - 24, 18), f"t = {t[i]:.2f} s", font=small, fill=(60, 60, 60), anchor="ra")
        ff.stdin.write(img.tobytes())
    for _ in range(int(round(HOLD * fps))):                    # the rag at rest a while longer
        ff.stdin.write(img.tobytes())
    ff.stdin.close()
    ff.wait()
    renderer.close()
    print("wrote", out, f"{len(t)} frames, {t[-1]:.1f} s")


if __name__ == "__main__":
    for name in sys.argv[1:] or [n for n in VIDEOS if (DATA / f"{n}.npz").exists()]:
        render(name)

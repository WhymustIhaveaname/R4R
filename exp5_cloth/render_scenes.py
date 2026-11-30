"""Videos of the three experiments, each as long as its loss window: shake, pick and place, wipe.

  MUJOCO_GL=egl uv run python render_scenes.py [shake pick wipe]    # results/video_exp{1,2,3}_*.mp4
"""

import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import figures as F  # noqa: E402

import common as C  # noqa: E402
import scenes  # noqa: E402

W, H, FPS = 1280, 800, 30
CLOTH_RGBA = (0.93, 0.62, 0.25, 1)


def camera(lookat, distance, azimuth, elevation):
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = lookat
    cam.distance, cam.azimuth, cam.elevation = distance, azimuth, elevation
    return cam


def frame(r, d, cam, lines):
    r.update_scene(d, cam)
    img = r.render().copy()
    img[img.sum(axis=2) < 6] = 248            # MuJoCo's empty background is black: paint it white
    im = Image.fromarray(img)
    dr = ImageDraw.Draw(im)
    font = F.gif_font(26)
    for i, s in enumerate(lines):
        dr.text((12, 8 + i * 32), s, fill=(20, 20, 20), font=font)
    return np.asarray(im)


def video(name, out, cam, lines):
    """lines(t, f): the label, f the hand's force averaged over the frame."""
    frames, state = [], {}

    def cb(m, d, t, f):
        if "r" not in state:
            m.flex_rgba[0] = CLOTH_RGBA
            m.vis.global_.offwidth, m.vis.global_.offheight = W, H
            m.vis.headlight.ambient[:] = 0.45
            m.vis.headlight.diffuse[:] = 0.6
            m.vis.headlight.specular[:] = 0.1
            state["r"] = mujoco.Renderer(m, H, W)
        frames.append(frame(state["r"], d, cam, lines(t, f)))

    scenes.run(name, fps=FPS, callback=cb)
    state["r"].close()
    path = C.RESULTS / f"video_{out}.mp4"
    with imageio.get_writer(path, fps=FPS, codec="libx264", quality=8) as w:
        for f in frames:
            w.append_data(f)
    print(path, len(frames), "frames")


def shake_lines(t, f):
    return ["1. shake a cloth held at two corners",
            "Coltraro's polyester A2 on a hanger, the corners following the tracked data",
            f"t = {t:4.1f} s   1x"]


def pick_lines(t, f):
    return ["2. pick up a rag by a corner, carry it, lay it down",
            "30 x 30 cm dish cloth, 18 g; the jaws squeeze 2 N; table mu 0.3",
            f"t = {t:4.1f} s   1x"]


def wipe_lines(t, f):
    weight = 4 * scenes.RHO_A * scenes.FOLDED**2 * C.G
    coulomb = scenes.MU_TABLE * (scenes.N_PALM + weight)
    return ["3. wipe a table with a 40 x 40 cm rag folded in four: one 4 mm sheet for the 4 layers",
            f"the hand presses 5 N, strokes +-10 cm, then a circle; table mu 0.3, Coulomb pull {coulomb:.2f} N",
            f"t = {t:4.1f} s   1x   pull on the hand {np.hypot(f[0], f[1]):.2f} N"]


if __name__ == "__main__":
    which = sys.argv[1:] or ["shake", "pick", "wipe"]
    if "shake" in which:
        import coltraro
        import shake
        _, P, _ = coltraro.load(shake.TAKE)
        video("shake", "exp1_shake", camera(P[0].mean(0) - [0, 0, 0.06], 1.25, 160, -10), shake_lines)
    if "pick" in which:
        video("pick", "exp2_pick_place", camera([0.4, 0.15, 0.18], 1.45, 120, -15), pick_lines)
    if "wipe" in which:
        video("wipe", "exp3_wipe", camera([0.1, 0.13, 0.02], 0.55, 225, -30), wipe_lines)

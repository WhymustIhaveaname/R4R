"""A human right hand in a light grip, posed from MakeHuman's base mesh (CC0), cached in ~/.cache/r4r.

MakeHuman's base mesh, default skeleton and skinning weights are public domain (CC0 1.0); this
script fetches them from a fixed commit of github.com/makehumancommunity/makehuman, skins the
right hand with the bones' rotations below and caches the result.

The hand is cut 3 cm up the forearm and the cut capped flat, like a plaster cast.  It is in the
scenes' frame: fingers along +x, palm down, thumb on +y; the forearm rises from the table at
FOREARM_UP, the wrist extended and the hand rolled until the heel of the palm and the middle and
ring fingertips rest on the plane z = 0, then the index, the little finger and the thumb flexed
at their knuckles until they rest there too, as a relaxed hand's fingers settle onto what it
presses; the centre of what rests on the plane at x = y = 0.

  uv run python hand_mesh.py [--grip 1.0]
"""

import argparse
import json
import urllib.request
from pathlib import Path

import numpy as np

COMMIT = "a8bc2d54ff0ac92e78ff71431b1023eda42bf482"
URL = f"https://raw.githubusercontent.com/makehumancommunity/makehuman/{COMMIT}/makehuman/data/"
FILES = {"base.obj": "3dobjs/base.obj", "default.mhskel": "rigs/default.mhskel",
         "default_weights.mhw": "rigs/default_weights.mhw"}
CACHE = Path.home() / ".cache" / "r4r"
SCALE = 0.1                           # MakeHuman's unit is the decimetre

FOREARM = 0.03                        # m of forearm kept past the wrist
FOREARM_UP = np.radians(15)           # the forearm rises from the table at 15 degrees
FINGERS = {2: "index", 3: "middle", 4: "ring", 5: "little"}
# a light grip: flexion (degrees) at the knuckle, middle and end joints, more toward the little finger
CURL = {2: (25, 35, 20), 3: (30, 40, 22), 4: (35, 45, 25), 5: (40, 50, 25)}
THUMB_CURL = (0, 10, 10)              # base (toward the palm), middle, end


def fetch():
    d = CACHE / "makehuman"
    d.mkdir(parents=True, exist_ok=True)
    for name, path in FILES.items():
        if not (d / name).exists():
            urllib.request.urlretrieve(URL + path, d / name)
    return d


def load():
    d = fetch()
    V, F, group = [], [], None
    for line in open(d / "base.obj"):
        if line.startswith("v "):
            V.append([float(x) for x in line.split()[1:4]])
        elif line.startswith("g "):
            group = line.split()[1]
        elif line.startswith("f ") and group == "body":
            q = [int(t.split("/")[0]) - 1 for t in line.split()[1:]]
            F += [(q[0], q[1], q[2]), (q[0], q[2], q[3])] if len(q) == 4 else [tuple(q)]
    V = np.array(V) * SCALE
    sk = json.load(open(d / "default.mhskel"))
    joint = lambda name: V[sk["joints"][name]].mean(0)
    bones = {b: dict(parent=v["parent"], head=joint(v["head"]), tail=joint(v["tail"]))
             for b, v in sk["bones"].items() if b.endswith(".R")}
    weights = json.load(open(d / "default_weights.mhw"))["weights"]
    return V, np.array(F), bones, weights


def rotation(axis, angle):
    k = axis / np.linalg.norm(axis)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


def unit(v):
    return v / np.linalg.norm(v)


class Hand:
    def __init__(self):
        self.V, self.F, self.bones, w = load()
        B = self.bones
        self.palm_bones = ["wrist.R"] + [f"metacarpal{i}.R" for i in range(1, 5)]
        self.hand_bones = self.palm_bones + [f"finger{f}-{k}.R" for f in range(1, 6) for k in range(1, 4)]
        self.W = {b: np.zeros(len(self.V)) for b in w if b.endswith(".R")}
        for b in self.W:
            for v, x in w[b]:
                self.W[b][v] += x
        self.wrist = B["wrist.R"]["head"]
        self.forearm = unit(B["lowerarm02.R"]["tail"] - B["lowerarm02.R"]["head"])
        along = unit(B["finger3-1.R"]["head"] - self.wrist)
        self.along = along
        radial = unit(B["finger2-1.R"]["head"] - B["finger5-1.R"]["head"])
        self.palmar = unit(np.cross(radial, along))        # a right hand's palm faces r x d
        self.palm_centre = (B["finger3-1.R"]["head"] + self.wrist) / 2 + 0.02 * self.palmar
        # each vertex's segment: the hand bone that moves it most; the palm and wrist as one
        stack = np.array([self.W[b] for b in self.hand_bones])
        self.label = np.array(self.hand_bones)[stack.argmax(0)]
        self.label[np.isin(self.label, self.palm_bones)] = "palm"
        # the skin only: base.obj also holds helper geometry (the joints' cubes, inside the fingers)
        skin = np.isin(np.arange(len(self.V)), self.F)
        self.near = (stack.sum(0) + self.W["lowerarm02.R"] > 0.5) & skin

    def axis(self, b):
        """The axis about which a positive angle flexes bone b toward the palm."""
        h, t = self.bones[b]["head"], self.bones[b]["tail"]
        u = unit(t - h)
        n = self.palmar if not b.startswith("finger1") else unit(self.palm_centre - h)
        n = n - (n @ u) * u
        return np.cross(u, unit(n))

    def skin(self, grip=1.0, wrist_up=0.0, flex=None):
        """Vertices with the fingers curled `grip` times CURL, the wrist extended `wrist_up` rad
        and the knuckles in `flex` (finger number: rad) flexed more, the thumb (1) turned about the
        hand's long axis."""
        flex = flex or {}
        ang = {"wrist.R": -wrist_up}
        for f, c in CURL.items():
            for k in range(3):
                ang[f"finger{f}-{k + 1}.R"] = grip * np.radians(c[k]) + (flex.get(f, 0.0) if k == 0 else 0)
        for k in range(3):
            ang[f"finger1-{k + 1}.R"] = grip * np.radians(THUMB_CURL[k])
        T = {}
        for b in self.hand_bones:
            p = self.bones[b]["parent"]
            R = rotation(self.axis(b), ang.get(b, 0.0))
            if b == "finger1-1.R":       # flex[1]: the thumb turned about the hand's long axis
                R = rotation(self.along, flex.get(1, 0.0)) @ R
            h = self.bones[b]["head"]
            local = np.eye(4)
            local[:3, :3], local[:3, 3] = R, h - R @ h
            T[b] = (T[p] if p in T else np.eye(4)) @ local
        out = np.zeros_like(self.V)
        total = np.zeros(len(self.V))
        for b, wb in self.W.items():
            M = T.get(b, np.eye(4))
            out += wb[:, None] * (self.V @ M[:3, :3].T + M[:3, 3])
            total += wb
        rest = total < 1e-9
        out[~rest] /= total[~rest, None]
        out[rest] = self.V[rest]
        return out

    def frame(self, roll, pitch):
        """Rows: the scenes' axes in MakeHuman's frame, with the forearm's pitch and the roll."""
        x = self.forearm
        z = unit(-self.palmar + (self.palmar @ x) * x)
        return rot_y(pitch) @ rot_x(roll) @ np.array([x, np.cross(z, x), z])


def rot_x(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rot_y(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def boundary_loop(faces):
    """The one boundary loop of a mesh with one hole, ordered as the faces run along it."""
    nxt = {}
    edges = {(a, b) for f in faces for a, b in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0]))}
    for a, b in edges:
        if (b, a) not in edges:
            nxt[a] = b
    start = next(iter(nxt))
    loop = [start]
    while nxt[loop[-1]] != start:
        loop.append(nxt[loop[-1]])
    assert len(loop) == len(nxt), "more than one hole"
    return loop


def subdivide(verts, faces):
    """Each triangle into four by its edges' midpoints."""
    mid, out_v = {}, list(verts)

    def m(a, b):
        k = (min(a, b), max(a, b))
        if k not in mid:
            mid[k] = len(out_v)
            out_v.append((verts[a] + verts[b]) / 2)
        return mid[k]
    out_f = []
    for a, b, c in faces:
        ab, bc, ca = m(a, b), m(b, c), m(c, a)
        out_f += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
    return np.array(out_v), np.array(out_f)


def taubin(verts, faces, n=10, lam=0.5, mu=-0.53):
    """Smooth without shrinking (Taubin 1995), uniform weights."""
    nb = [set() for _ in verts]
    for a, b, c in faces:
        nb[a] |= {b, c}
        nb[b] |= {a, c}
        nb[c] |= {a, b}
    idx = [np.array(sorted(s)) for s in nb]
    v = verts.copy()
    for _ in range(n):
        for s in (lam, mu):
            v = v + s * (np.array([v[i].mean(0) for i in idx]) - v)
    return v


def posed(grip=1.0):
    H = Hand()
    lab = H.label
    heel = (lab == "palm") & ((H.V - H.wrist) @ H.forearm > -0.01) & H.near     # with the wrist crease
    thumb = np.char.startswith(lab, "finger1") & H.near
    tip = {f: (lab == f"finger{f}-3.R") & H.near for f in FINGERS}

    pitch = FOREARM_UP

    def lows(v, roll, groups):
        zz = (v @ H.frame(roll, pitch).T)[:, 2]
        return np.array([zz[g].min() for g in groups])

    best = (np.inf, None)
    for u in np.radians(np.arange(0, 70.1, 1)):
        v = H.skin(grip, u)
        for r in np.radians(np.arange(-25, 25.1, 0.5)):
            lo = lows(v, r, [heel, tip[3], tip[4]])
            if np.ptp(lo) < best[0]:
                best = (np.ptp(lo), (u, r))
    up, roll = best[1]
    flex = {}
    for f, g in ((2, tip[2]), (5, tip[5]), (1, thumb)):
        ds = np.radians(np.arange(-60, 40.1, 0.5))
        gaps = [np.subtract(*lows(H.skin(grip, up, {**flex, f: d_}), roll, [g, heel])) for d_ in ds]
        flex[f] = ds[np.argmin(np.abs(gaps))]
    vp = H.skin(grip, up, flex)
    rest = lows(vp, roll, [heel, thumb] + list(tip.values()))
    spread = np.ptp(rest)

    # the hand and 3 cm of forearm, the cut capped flat
    cut = H.near & ((H.V - H.wrist) @ H.forearm > -FOREARM)
    cut &= np.isin(np.arange(len(H.V)), H.F[cut[H.F].all(1)])     # only vertices on kept faces
    idx = -np.ones(len(H.V), int)
    idx[cut] = np.arange(cut.sum())
    faces = idx[H.F[cut[H.F].all(1)]]
    verts, label = vp[cut].copy(), lab[cut]
    loop = boundary_loop(faces)
    d = (verts[loop] - H.wrist) @ H.forearm
    verts[loop] -= (d + FOREARM)[:, None] * H.forearm
    c = len(verts)
    verts = np.vstack([verts, verts[loop].mean(0)])
    label = np.append(label, "palm")
    faces = np.vstack([faces, [(loop[(i + 1) % len(loop)], loop[i], c) for i in range(len(loop))]])

    verts = verts @ H.frame(roll, pitch).T
    verts[:, 2] -= verts[:, 2].min()
    foot = verts[:, 2] < 0.006
    verts[:, :2] -= (verts[foot, :2].min(0) + verts[foot, :2].max(0)) / 2
    print(f"grip {grip}: wrist extended {np.degrees(up):.0f} deg, rolled {np.degrees(roll):.1f} deg, "
          f"knuckles flexed {[round(float(np.degrees(a)), 1) for a in flex.values()]} deg more; "
          f"heel, thumb and fingertips within {spread * 1e3:.1f} mm of the table")
    return verts, faces, label


def hand(grip=1.0):
    """(visual vertices, visual faces, collision parts): the parts are the vertices of the palm
    and of each finger segment, for convex hulls."""
    path = CACHE / f"mh_hand_grip{grip:g}.npz"
    if not path.exists():
        verts, faces, label = posed(grip)
        vv, vf = subdivide(verts, faces)
        vv = taubin(vv, vf)
        np.savez(path, verts=vv, faces=vf, coarse=verts, label=label)
    z = np.load(path, allow_pickle=False)
    names = ["palm"] + [f"finger{f}-{k}.R" for f in range(1, 6) for k in range(1, 4)]
    parts = [z["coarse"][z["label"] == n] for n in names]
    return z["verts"], z["faces"], [p for p in parts if len(p) >= 4]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--grip", type=float, default=1.0)
    a = ap.parse_args()
    v, f, parts = hand(a.grip)
    print(len(v), "vertices", len(f), "faces, extent", np.round(v.max(0) - v.min(0), 3),
          "parts", [len(p) for p in parts])

"""Coltraro et al. 2025's OptiTrack takes: markers as arrays, in a frame with z up.

The CSVs (Motive export, 120 Hz, metres) have Y up.  Here x is along the cloth's top edge
(the data's Z), y the depth (the data's X), z up (the data's Y).  An A2 cloth carries 20
markers in 4 rows of 5; marker k sits in row (k - 1) // 5 from the top and column (k - 1) % 5,
column 0 being marker 1's corner.  An A3 cloth carries 12, in 3 rows of 4.
"""

import csv
from pathlib import Path

import numpy as np

ROOT = Path("/data/datasets/coltraro2025_cloth_mocap/tracking_dataset")
SIZE = {"A2": (0.594, 0.42), "A3": (0.42, 0.297)}       # width along the top edge, height
GRID = {"A2": (5, 4), "A3": (4, 3)}                       # markers per row, rows
DENSITY = {"polyester": 0.1042, "cotton": 0.3046, "wool": 0.1804, "denim": 0.3046}  # kg / m^2


def load(name, folder="Free-hanging"):
    """(t, P, ids): times (s), positions (T, n_markers, 3) ordered by marker id, the ids."""
    rows = list(csv.reader(open(ROOT / folder / name)))
    ids = rows[3][2::3]
    head = next(i for i, r in enumerate(rows) if r and r[0] == "Frame")
    data = np.array([[np.nan if x == "" else float(x) for x in r[2:2 + 3 * len(ids)]]
                     for r in rows[head + 1:] if r and r[0] != ""])
    t = np.array([float(r[1]) for r in rows[head + 1:] if r and r[0] != ""])
    P = data.reshape(len(data), len(ids), 3)
    order = np.argsort([int(i) for i in ids])
    P = P[:, order][:, :, [2, 0, 1]]
    return t, P, sorted(int(i) for i in ids)


def material_coords(size="A2"):
    """(u, v) of each marker on the flat cloth: u along the top edge, v down from it."""
    (w, hgt), (nc, nr) = SIZE[size], GRID[size]
    k = np.arange(nc * nr)
    return np.c_[(k % nc) * w / (nc - 1), (k // nc) * hgt / (nr - 1)]


def corners(size="A2"):
    """Indices (0-based) of the two upper corners: markers 1 and 5 (A2), 1 and 4 (A3)."""
    return (0, GRID[size][0] - 1)

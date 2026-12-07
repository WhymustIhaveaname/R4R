"""The pinch and the wipe: the same scenes in every engine, what is read, and Coulomb's answers.

pinch:  a strip LX x LY of the rag (common.RAG_RHO_A, Y0, D0), its end PAD long between two rigid pads PAD_SIZE
        (the lower fixed, the upper pressed with N and free only along z), MU_PAD between the cloth and either pad,
        no gravity.  The far edge is pulled along the strip by T, split by edge length.  Coulomb: the pinch holds up
        to T = 2 MU_PAD N (both faces) and below it does not move.
        ramp:  T rises with every step (2 MU N in RAMP_TO_COULOMB s) after SQUEEZE s, constant within a step;
               read the pull applied in the step at whose end the pinched end has first slipped HOLD_SLIP (from where
               it was when the pull began): the holding force, to a step's increase of the pull (h / 2 s of 2 mu N).
        creep: T = CREEP_RHO * 2 MU N held after SQUEEZE for CREEP_T s ("creep20": CREEP_LONG_T s); read the pinched
               end's slip speed fitted over the last CREEP_FIT s.  An operational reading over a finite time: the
               slow creeps take longer than 8 s to become steady (MuJoCo's steady law: runs/grip.creep_law).
        Either test stops when the pinched end has moved SLIPPED_OUT on average ("slipped out": a proxy, the
        pinched length being PAD).
wipe:   a square WIPE_CLOTH of the rag flat on a table, a rigid plate PLATE on it, its weight N_WIPE; MU_PLATE
        between plate and cloth, MU_TABLE between cloth and table (and plate and table).  The plate is driven
        along x by a PD force (gains K_PD, critical damping) towards a target that moves WIPE_STROKE at the speed
        v (after a smooth start), and held at y = 0 by the same law.  Coulomb: the cloth moves with the plate
        (MU_PLATE N > MU_TABLE (N + m g)), the drag is MU_TABLE (N + m g) and the cloth does not slip under the
        plate.
        Read over the stroke at full speed: the PD force along x (the drag), its mean over Coulomb's and its RMS
        about the mean; the cloth's slip behind the plate over the stroke; the plate's vertical force from its
        motion, M (g + z''), its RMS about N.

The creep laws (NOTES, 2026-11-28):
  libuipc   v = eps_v (1 - sqrt(1 - rho)) under a pinch at rho = T / (2 mu N); the friction f1(v / eps_v) mu N of a
            cloth dragged at v, f1(z) = 2 z - z^2 below 1.
  MuJoCo    soft friction (elliptic cone): every friction row j pushes back with B_j / R_j times its velocity, and
            under `discrete` its reference is divided by 1 + h B_j (mj_referenceConstraint) while its R is the normal
            row's over impratio: v = T (1 + h B) / sum_j (B_j / R_j) (t_j . x)^2 (runs/grip.creep_law), and
            B / R = 2 impratio d / (d_w tau (1 - d) A_hat) (1 + h B + h^2 K d).
"""

import numpy as np

from theory import common as C

# the pinch
LX, LY = 0.10, 0.04          # m: the strip
PAD = 0.02                   # m: the pinched length of the strip's end
PAD_SIZE = (0.03, 0.06, 0.01)  # m: each pad, along the pull, across, thick; it spans x in [-1, 2] cm
N_PINCH = 1.0                # N
MU_PAD = 0.9                 # cloth on a silicone pad: 0.86 to 1.28 (Herz and Kyosev 2024, Table 2)
SQUEEZE = 0.3                # s: the pads close before the pull
RAMP_TO_COULOMB = 2.0        # s: the ramp reaches 2 mu N this long after it starts, and goes on to 1.5 times that
HOLD_SLIP = 1e-3             # m: the slip that ends the hold
CREEP_RHO = 0.5              # the creep test's pull, over 2 mu N
CREEP_T, CREEP_FIT = 8.0, 3.0   # s: the creep test's pull lasts CREEP_T, its speed fitted over the last CREEP_FIT: a
                                # slow creep takes seconds to become steady (the stretch spreads under the pads)
CREEP_LONG_T = 20.0             # s: "creep20", the same longer, to see the slow creeps reach their steady law
SLIPPED_OUT = 0.03              # m: the pinched end's mean move at which a test stops (the pads hold 2 cm of it)

# the wipe
WIPE_CLOTH = 0.10            # m: the cloth's side
PLATE = (0.06, 0.06, 0.01)   # m
N_WIPE = 5.0                 # N: the plate's weight
MU_PLATE = 0.9               # the plate (a hand, a pad) on the cloth
MU_TABLE = C.MU_TABLE        # 0.3: cloth on a melamine or glass table
WIPE_STROKE = 0.04           # m
WIPE_SPEEDS = (0.01, 0.1)    # m/s: a slow and a brisk wipe (the plan's hand reached 0.16 m/s)
K_PD = 2000.0                # N/m: the drive's stiffness; its damping is critical for the plate's mass
SETTLE_WIPE = 0.3            # s: the plate settles on the cloth before the stroke
ACCEL_T = 0.1                # s: the target's speed rises from 0 to v as (1 - cos) over this long
WIPE_SKIP = 0.25             # of the stroke at full speed: left out of the averages (the start's transient)


def coulomb_pinch():
    return 2 * MU_PAD * N_PINCH


def strip_mesh(dx):
    """The pinch's strip, alternating mesh, its pinched end at x in [0, PAD], centred in y; the far edge's vertices
    and their share of the pull (by edge length); the pinched vertices."""
    from theory import meshes
    pts, tris = meshes.make("alternating", LX, LY, int(round(LX / dx)), int(round(LY / dx)))
    pts = pts.copy()
    pts[:, 1] -= LY / 2
    far = np.flatnonzero(pts[:, 0] > LX - 1e-9)
    w = np.ones(len(far))
    w[[0, -1]] = 0.5
    return pts, tris, far, w / w.sum(), np.flatnonzero(pts[:, 0] < PAD - 1e-9)


def pull(t, test):
    """The pull (N) at time t of the test, "ramp", "creep" or "creep20"; a step from t applies pull(t)."""
    if t < SQUEEZE - 1e-12:
        return 0.0
    if test.startswith("creep"):
        return CREEP_RHO * coulomb_pinch()
    return coulomb_pinch() * min(1.5, (t - SQUEEZE) / RAMP_TO_COULOMB)


def duration(test):
    return SQUEEZE + {"creep": CREEP_T, "creep20": CREEP_LONG_T, "ramp": 1.5 * RAMP_TO_COULOMB}[test]


def ramp_step(h):
    """A step's increase of the ramp's pull, over 2 mu N: the holding force's resolution."""
    return h / RAMP_TO_COULOMB


def read_creep(t, slip):
    """The creep test's reading: the slip speed (m/s) fitted over the last CREEP_FIT s of the record."""
    t, slip = np.asarray(t), np.asarray(slip)
    k = t > t.max() - CREEP_FIT - 1e-9
    return float(np.polyfit(t[k], slip[k], 1)[0])


def creep_libuipc(eps_v, rho=CREEP_RHO):
    return eps_v * (1 - np.sqrt(1 - rho))


def wipe_mesh(dx):
    """The wipe's cloth, centred on the origin, flat at z = 0."""
    from theory import meshes
    n = int(round(WIPE_CLOTH / dx))
    pts, tris = meshes.make("alternating", WIPE_CLOTH, WIPE_CLOTH, n, n)
    pts = pts.copy()
    pts[:, :2] -= WIPE_CLOTH / 2
    return pts, tris


def plate_mass():
    return N_WIPE / C.G


def target(t, v):
    """The plate's target x at time t of a stroke at speed v: still until SETTLE_WIPE, then the speed rises as
    (1 - cos) over ACCEL_T, then constant, until the target has gone WIPE_STROKE."""
    s = t - SETTLE_WIPE
    if s <= 0:
        return 0.0
    if s < ACCEL_T:
        x = v * (s - ACCEL_T / np.pi * np.sin(np.pi * s / ACCEL_T)) / 2
    else:
        x = v * (ACCEL_T / 2 + (s - ACCEL_T))
    return min(x, WIPE_STROKE)


def wipe_duration(v):
    return SETTLE_WIPE + ACCEL_T / 2 + WIPE_STROKE / v


def pd_force(x, xdot, x_target, v_target):
    """The drive's force along one axis: stiffness K_PD, critical damping for the plate's mass."""
    c = 2 * np.sqrt(K_PD * plate_mass())
    return K_PD * (x_target - x) + c * (v_target - xdot)


def coulomb_wipe(cloth_mass):
    return MU_TABLE * (N_WIPE + cloth_mass * C.G)


def read_wipe(t, F, x_plate, x_cloth, z_plate, v, cloth_mass, h):
    """The wipe's readings over the stroke at full speed (the target moving at v, less its first WIPE_SKIP)."""
    t, F, x_plate, x_cloth, z_plate = map(np.asarray, (t, F, x_plate, x_cloth, z_plate))
    start = SETTLE_WIPE + ACCEL_T
    end = SETTLE_WIPE + ACCEL_T / 2 + WIPE_STROKE / v
    k = (t > start + WIPE_SKIP * (end - start)) & (t <= end + 1e-9)
    ref = coulomb_wipe(cloth_mass)
    lag = x_plate - x_cloth                                  # the cloth's slip behind the plate
    travel = x_plate[k][-1] - x_plate[k][0]
    # the plate's vertical force from its motion: M (g + z''), z'' by central differences of the reads at every step
    zdd = (z_plate[2:] - 2 * z_plate[1:-1] + z_plate[:-2]) / h ** 2
    kk = k[1:-1]
    normal = plate_mass() * (C.G + zdd[kk])
    return dict(drag_over_coulomb=float(F[k].mean() / ref), drag_rms_over_coulomb=float(F[k].std() / ref),
                slip_over_travel=float((lag[k][-1] - lag[k][0]) / travel), travel=float(travel),
                normal_mean_over_N=float(normal.mean() / N_WIPE), normal_rms_over_N=float(normal.std() / N_WIPE),
                coulomb=ref)


TRACE_POINTS = 100


def trace(**columns):
    """A run's record for its JSON: at most TRACE_POINTS rows, evenly picked, 6 significant digits."""
    n = len(next(iter(columns.values())))
    k = max(1, int(np.ceil(n / TRACE_POINTS)))
    return {name: [float(f"{v:.6g}") for v in np.asarray(col)[::k]] for name, col in columns.items()}

"""MuJoCo's soft constraint rows at rest: the force a row makes at residual r, the law the statics of the lift and of
the hanging sheet are built on (mujoco_statics.py, runs/mjw_hang.py, runs/swing.py).

At rest (a = 0, v = 0) the solver's force is f = D (a_ref - J a) with a_ref = -K d r, D = 1 / R,
R = (1 - d) / d * A_hat and K = 1 / (d_max tau)^2 (solref's damping ratio 1): f = K d^2 r / ((1 - d) A_hat).  The
`discrete` integrator divides R and a_ref by the same factor (mj_makeImpedance, mj_referenceConstraint), so its
statics are these.  Checked against MuJoCo's own rows (mujoco_statics.check).
"""

SOLREF = (0.02, 1.0)                   # MuJoCo's defaults: the table's contact in the lift
SOLIMP = (0.9, 0.95, 0.001, 0.5, 2.0)
TAU0, DX0 = 0.02, 0.08                 # the edge equalities' time constant TAU0 dx / DX0: the pilot's counterterm


def impedance(r, solimp=SOLIMP):
    """MuJoCo's impedance d(|r|) (getimpedance, engine_core_constraint.c); numpy or torch."""
    d0, dmax, width, mid, p = solimp
    x = abs(r) / width
    x = x.clip(max=1.0) if hasattr(x, "clip") else min(x, 1.0)
    lo = x**p / mid ** (p - 1)
    hi = 1 - (1 - x) ** p / (1 - mid) ** (p - 1)
    y = lo * (x <= mid) + hi * (x > mid)
    return d0 + y * (dmax - d0)


def row_force(r, tau, a_hat, solimp=SOLIMP):
    """The force of a soft row at rest with residual r, time constant tau, inverse weight a_hat."""
    d = impedance(r, solimp)
    return d * d * r / ((1 - d) * a_hat * solimp[1] ** 2 * tau**2)


def sink():
    """How far a vertex at rest on the table sinks into its contact: row_force = m g with A_hat = 1 / m, whatever m."""
    from scipy.optimize import brentq
    from theory import common as C
    return brentq(lambda r: row_force(r, SOLREF[0], 1.0) - C.G, 1e-9, 0.01, xtol=1e-15)


def edge_tau(dx):
    """The edge equalities' solref time constant on cells of dx: MuJoCo's default 20 ms at 8 cm, in proportion."""
    return TAU0 * dx / DX0

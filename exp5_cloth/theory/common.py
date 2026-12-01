"""Shared constants and the measurement of one damped mode, for experiment 5.

The cloth is a plain-cotton-like rag: rho_A in the range of plain cotton, D in its KES and
cantilever range (NOTES.md, External data).  The membrane stiffness Y = E t and the damping
ratio are round values: no source gives them for a rag.  nu = 0, so that a strip in cylindrical
bending is exactly a beam of rigidity D per unit width.
"""

import warnings
from pathlib import Path

import numpy as np
from scipy.optimize import OptimizeWarning, curve_fit, least_squares

HERE = Path(__file__).resolve().parents[1]          # exp5_cloth
RESULTS = HERE / "results"

RHO_A = 0.15      # kg / m^2
D0 = 5e-6         # N m
Y0 = 1000.0       # N / m, membrane stiffness E t
NU = 0.0
ZETA0 = 0.05      # damping ratio of the mode under test
G = 9.81

# the rag of the lift and the drape: a dish cloth
RAG_SIDE = 0.30       # m
RAG_RHO_A = 0.2       # kg / m^2
RAG_RADIUS = 5e-4     # m, half its thickness (the contact offset)
MU_TABLE = 0.3        # cloth on a melamine or glass table (Petrik 2016, Truncyte 2006)


def thickness_and_E(D, Y=Y0, nu=NU):
    """(t, E) of an isotropic plate with bending rigidity D and membrane stiffness Y."""
    t = np.sqrt(12 * D * (1 - nu**2) / Y)
    return t, Y / t


def damped_sine(t, a, s, wd, ph):
    return a * np.exp(-s * t) * np.sin(wd * t + ph)


def measure(t, q, w_guess, z_guess=ZETA0):
    """(omega, zeta) of q(t) = a exp(-zeta w t) sin(w_d t + p); amplitude and phase are free."""
    if not np.all(np.isfinite(q)) or np.abs(q).max() == 0:
        return np.nan, np.nan
    a0 = np.abs(q).max()
    best = None
    for ph in (0.0, 1.5, 3.0, 4.5):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", OptimizeWarning)
                p, _ = curve_fit(damped_sine, t, q, p0=[a0, z_guess * w_guess, w_guess, ph],
                                 maxfev=20000)
        except RuntimeError:
            continue
        r = np.sum((damped_sine(t, *p) - q) ** 2)
        if best is None or r < best[0]:
            best = (r, p)
    if best is None:
        return np.nan, np.nan
    a, s, wd, ph = best[1]
    wn = np.hypot(s, abs(wd))
    return float(wn), float(s / wn)


def fit(measure_at, w_target, z_target, starts=((0.0, None),), zeta_free=True, diff_step=1e-5):
    """Solve omega(D*, zeta*) = w_target, zeta(D*, zeta*) = z_target.

    measure_at(D_ratio, zeta_param) returns the scheme's (omega, zeta).  Returns
    (D*/D, zeta*, misfit, nfev).  With zeta_free False the damping parameter stays at zero and
    D* is fitted to the frequency alone; the scheme's own damping is returned as zeta*.
    """
    best = None
    for x0 in starts:
        x0 = [x0[0], z_target if x0[1] is None else x0[1]]
        x0 = np.asarray(x0 if zeta_free else x0[:1], float)

        def fun(x):
            w, z = measure_at(np.exp(x[0]), x[1] if zeta_free else 0.0)
            if not np.isfinite(w):
                return np.full(len(x), 10.0)
            r = [np.log(w / w_target)]
            return np.array(r + [z - z_target] if zeta_free else r)

        res = least_squares(fun, x0, method="lm", diff_step=diff_step, x_scale=0.01,
                            xtol=1e-12, ftol=1e-14, max_nfev=40)
        misfit = float(np.linalg.norm(res.fun))
        if best is None or misfit < best[2]:
            Dr = float(np.exp(res.x[0]))
            Z = float(res.x[1]) if zeta_free else measure_at(Dr, 0.0)[1]
            best = (Dr, Z, misfit, int(res.nfev))
    return best


def measure_multi(t, q, w_guesses, target, z_guess=0.01):
    """(omega, zeta) of the component nearest w_guesses[target] in a sum of damped sines.

    The continuum's mode shape excites the mesh's neighbouring modes too; a single damped sine
    would read their beating as damping.  One damped sine per guess, fitted together.
    """
    if not np.all(np.isfinite(q)) or np.abs(q).max() == 0:
        return np.nan, np.nan
    k = len(w_guesses)
    a0 = np.abs(q).max()

    def model(t, *p):
        p = np.reshape(p, (k, 4))
        return sum(damped_sine(t, *pi) for pi in p)

    best = None
    for ph in (0.0, 1.5, 3.0, 4.5):
        p0 = np.concatenate([[a0 * (1 if i == target else 0.1), z_guess * w, w, ph]
                             for i, w in enumerate(w_guesses)])
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", OptimizeWarning)
                p, _ = curve_fit(model, t, q, p0=p0, maxfev=40000)
        except RuntimeError:
            continue
        r = np.sum((model(t, *p) - q) ** 2)
        if best is None or r < best[0]:
            best = (r, np.reshape(p, (k, 4)))
    if best is None:
        return np.nan, np.nan
    P = best[1]
    wn = np.hypot(P[:, 1], np.abs(P[:, 2]))
    i = int(np.argmin(np.abs(wn - w_guesses[target])))
    return float(wn[i]), float(P[i, 1] / wn[i])

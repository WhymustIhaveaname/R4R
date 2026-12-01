"""Markdown tables of the Genesis/libuipc cloth flows (results/genesis_ipc/*.json).

  python plots/genesis_ipc_tables.py
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))          # exp5_cloth, for its packages

from theory import common as C  # noqa: E402
from engines import strip  # noqa: E402
from engines import hang  # noqa: E402

DIR = C.RESULTS / "genesis_ipc"


def fmt(x, f="{:.4f}"):
    return "skip" if x is None or not np.isfinite(x) else f.format(x)


def strip_tables(kind):
    p = DIR / f"strip_{kind}.json"
    if not p.exists():
        return
    res = json.loads(p.read_text())
    dxs = sorted({v["dx"] for v in res.values()}, reverse=True)
    hs = sorted({v["h"] for v in res.values()})
    get = lambda dx, h: res.get(f"dx={dx:g} h={h:g}", {})
    print(f"\n### strip, mesh {kind}\n")
    print("S_D(dx) = (omega_s / omega0)^2 at D0, omega_s = backward Euler's preimage of the measured omega_1;"
          " its spread over h; the linear prediction (libuipc's energy and masses, h = 0)\n")
    print("| dx (cm) | S_D (h = 1 ms) | spread over h | linear | S_omega2 at D0 (linear) |")
    print("|---|---|---|---|---|")
    for dx in dxs:
        v = [get(dx, h).get("S_D", np.nan) for h in hs]
        p1 = get(dx, hs[0]).get("linear_mode1", {})
        p2 = get(dx, hs[0]).get("linear_mode2", {})
        w0 = [strip.omega_continuum(i) for i in range(2)]
        spread = np.nanmax(np.abs(np.array(v) / v[0] - 1)) if np.isfinite(v[0]) else np.nan
        print(f"| {dx * 100:g} | {fmt(v[0], '{:.5f}')} | {fmt(spread, '{:.1e}')} | "
              f"{fmt((p1.get('omega_s', np.nan) / w0[0]) ** 2, '{:.5f}')} | {fmt(p2.get('omega_s', np.nan) / w0[1], '{:.4f}')} |")
    for title, key, pred, f in (("D*/D (fit to omega_1); in brackets T(h)/S_D from the linear S_D", "D_star", "D_star_pred", "{:.5f}"),
                                ("zeta* at D*; in brackets backward Euler's zeta at omega*", "zeta_star", "zeta_star_pred", "{:.5f}")):
        print(f"\n{title}\n")
        print("| dx (cm) | " + " | ".join(f"h {h * 1e3:g} ms" for h in hs) + " |")
        print("|---|" + "---|" * len(hs))
        for dx in dxs:
            cells = []
            for h in hs:
                pt = get(dx, h)
                if not pt or pt.get("skipped"):
                    cells.append("skip" if pt else "not run")
                else:
                    cells.append(f"{fmt(pt[key], f)} ({fmt(pt[pred], f)})")
            print(f"| {dx * 100:g} | " + " | ".join(cells) + " |")
    print("\nmode 2 at D*: omega_2 / omega_2,continuum and zeta_2; in brackets the linear prediction\n")
    print("| dx (cm) | " + " | ".join(f"h {h * 1e3:g} ms" for h in hs) + " |")
    print("|---|" + "---|" * len(hs))
    for dx in dxs:
        cells = []
        for h in hs:
            pt = get(dx, h)
            if not pt or pt.get("skipped") or "mode2_Dstar" not in pt:
                cells.append("skip")
                continue
            r, q = pt["mode2_Dstar"], pt["mode2_pred"]
            cells.append(f"{fmt(r.get('omega_ratio'))}, {fmt(r['zeta'], '{:.4f}')} "
                         f"({fmt(q['omega_ratio'])}, {fmt(q['zeta'], '{:.4f}')})")
        print(f"| {dx * 100:g} | " + " | ".join(cells) + " |")
    sp = [v["speed"] for v in res.values() if v.get("speed") is not None]
    print(f"\nspeed (simulated / wall time of the stepping): {min(sp):.3f}x to {max(sp):.2f}x")


def hang_tables(kind, start="continuum"):
    p = DIR / (f"hang_{kind}.json" if start == "continuum" else f"hang_{kind}_{start}.json")
    if not p.exists():
        return
    res = json.loads(p.read_text())
    dxs = sorted({v["dx"] for v in res.values()}, reverse=True)
    hs = sorted({v["h"] for v in res.values()})
    print(f"\n### hanging sheet, mesh {kind}, started in the {start} mode\n")
    for mode in (1, 2, 3):
        get = lambda dx, h: res.get(f"dx={dx:g} h={h:g} mode={mode}", {})
        print(f"\nmode {mode} (omega0 = {hang.omega_continuum(mode - 1):.4f} rad/s): omega/omega0, zeta;"
              " last columns: S_omega (preimage, h = 1 ms), its spread over h, the chain's S_omega,"
              " zeta - zeta_BE(omega_s) over h\n")
        print("| dx (cm) | " + " | ".join(f"h {h * 1e3:g} ms" for h in hs) + " | S_omega | spread | chain | excess zeta |")
        print("|---|" + "---|" * (len(hs) + 4))
        for dx in dxs:
            cells, S, ex = [], [], []
            for h in hs:
                r = get(dx, h)
                if not r or r.get("skipped"):
                    cells.append("skip" if r else "not run")
                    S.append(np.nan)
                    ex.append(np.nan)
                    continue
                bad = "*" if r["rest_over_amp"] > 1 else ""
                cells.append(f"{fmt(r['omega_ratio'])}, {fmt(r['zeta'], '{:.5f}')}{bad}")
                S.append(r["S_omega"])
                ex.append(r["zeta"] - r["zeta_from_omega_s"])
            S, ex = np.array(S), np.array(ex)
            spread = np.nanmax(np.abs(S / S[0] - 1)) if np.isfinite(S[0]) else np.nan
            chain = next((get(dx, h)["chain_S_omega"] for h in hs if "chain_S_omega" in get(dx, h)), np.nan)
            print(f"| {dx * 100:g} | " + " | ".join(cells) + f" | {fmt(S[0], '{:.5f}')} | {fmt(spread, '{:.1e}')} | "
                  f"{fmt(chain, '{:.5f}')} | {fmt(np.nanmin(ex), '{:.1e}')} to {fmt(np.nanmax(ex), '{:.1e}')} |")
    sp = [v["speed"] for v in res.values() if v.get("speed") is not None]
    sag = {v["dx"]: v["settle"]["sag"] for v in res.values()}
    print(f"\nspeed: {min(sp):.3f}x to {max(sp):.2f}x; settled sag (m) by dx: "
          + ", ".join(f"{dx * 100:g} cm {s:.3e}" for dx, s in sorted(sag.items(), reverse=True)))


if __name__ == "__main__":
    for kind in ("grid", "alternating", "unstructured"):
        strip_tables(kind)
    for kind in ("grid", "alternating", "unstructured"):
        hang_tables(kind)
        hang_tables(kind, "discrete")
    print("\n* the non-modal part of the motion exceeds the mode's amplitude (rest/amp > 1): the fit is not a mode")

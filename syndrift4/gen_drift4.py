#!/usr/bin/env python3
"""Water-sized drifting stream for the oracle retraining experiment.

Every setting below was fixed before any model was run on the stream; the YAML
written next to the data is the record.

Signal (4 channels, the width of the detector on the board), per channel:
    slow sine  (own period, AMP_SINE)   +   polynomial trend   +   N(0, NOISE)
The trend's SLOPE is a Legendre polynomial in x = 2t/L - 1 whose degree differs per
channel (SLOPE_DEGREES, shuffled; random sign), so each channel turns a different
number of times (2-5) and the channels drift independently -- random smooth
curves of the same order all correlate near |rho| = 1. It is rescaled so that its peak
|slope| times the median lag (LAG = 80 rows, drift_legacy analysis) lands in
SLOPE_LAG_SIGMA noise standard deviations: the residual the median leaves on the
trend stays visible but never runs away like the tail of GutenTAG's
poly-channels-all-of-3 (about 6.6 sigma there). The trend is the integral of that
slope, handed to GutenTAG as a polynomial in the row index. The measured
pairwise |rho| must stay below RHO_MAX.

Events: N_EVENTS mean shifts of +-OFFSET (same sign on every channel), EVENT_LEN
rows, on all four channels; each channel's onset is jittered by 0..JITTER rows
from the event position, so the channels coincide only in the events. Events
sit in the detect region only, MIN_GAP apart.

Split: the first PREFIX rows (clean) are the training prefix, the rest the
detect region, as drift_legacy_experiment/build_poly_split.py. Output in the
engine's row format via gutentag_bench_experiment/convert.py.

    python3 gen_drift4.py        (needs licenta/.venv-gutentag)
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
LICENTA = Path.home() / "HLS" / "VivadoProjects" / "licenta"   # only for the GutenTAG venv
sys.path.insert(0, str(HERE))
import convert  # noqa: E402

VENV = LICENTA / ".venv-gutentag/bin/python"
SEED = 20260925
NAME = "drift4"
LENGTH = 110_000
PREFIX = 22_000
CHANNELS = 4
NOISE = 0.1                       # noise std (GutenTAG: variance * amplitude)
AMP_SINE = 0.3
PERIODS = [3100, 4700, 6300, 8900]   # rows per sine cycle, one per channel
LAG = 80                          # rows, median lag measured on poly
SLOPE_LAG_SIGMA = (1.5, 3.0)      # peak |trend slope| * LAG, in NOISE units
RHO_MAX = 0.5
SLOPE_DEGREES = [2, 3, 4, 5]
N_EVENTS = 20
EVENT_LEN = (50, 150)
JITTER = 20
OFFSET = 1.0                      # 10 noise sigma, like the poly event's step
MIN_GAP = 1500
MARGIN = 500
# Variant "short" (python3 gen_drift4.py short -> drift4s): the SAME drift (same
# seed; the trends are drawn before the events) with water-like events instead:
# water's detect region has 56 events, median 22 rows (p10 21, p90 23), 1.67 %
# of rows, gaps from 29 rows (median 188). Chosen before any model ran on it.
# Variant "water" (-> drift4w): a steadier carrier so events stand out of the
# normal band, shaped after the water series. Water's slow wander spans 55-135
# row-noise sigma and its event peaks are ~0.15-0.6 of that span (26-60 % of
# events leave the normal band); drift4s is at ~0.02-0.05, i.e. every event sits
# inside the normal range. Here: the trend (same Legendre shapes) is rescaled to
# TREND_PP peak-to-peak, the sines shrink, each channel gets STEPS unlabelled
# level steps in the detect region (water has a few, e.g. ch1 near row 97k), and
# each event is a flickering burst: per-channel mean offset drawn from
# OFFSET_RANGE with its own sign per channel (as in water, where ch1/ch2 drop
# while ch0/ch3 go either way; one shared sign also pushes |rho| past RHO_MAX)
# plus noise raised FLICKER-fold. The event's "sign" is then unused.
# Event peaks land at ~0.7-1.4 of the normal span. (GutenTAG's variance anomaly
# divides by the amplitude once more than the base noise does, so its
# "variance" is the in-event noise std itself: FLICKER * NOISE.)
VARIANTS = {"short": dict(NAME="drift4s", N_EVENTS=65, EVENT_LEN=(18, 26), MIN_GAP=150),
            "water": dict(NAME="drift4w", N_EVENTS=65, EVENT_LEN=(18, 26), MIN_GAP=150,
                          AMP_SINE=0.15, TREND_PP=0.8, OFFSET_RANGE=(0.6, 1.6), FLICKER=3.0,
                          STEPS=1, STEP_RANGE=(0.2, 0.4))}
# Variant "water2" (-> drift4w2): drift4w with water's noise texture. Water's
# residual around its slow wander is smooth (autocorrelation 0.97-0.99 at lag 1,
# 0.2-0.9 at lag 100) and sensor-quantised (54-91 % of row-to-row steps are 0);
# drift4w's is white (lag-1 autocorrelation <= 0.27), which draws as jitter.
# Here the white noise shrinks to NOISE, an AR(1) wander of AR_STD with
# autocorrelation AR_LAG100 at lag 100 is added to every row, the burst noise
# is FLICKER_STD absolute, and the whole signal is held on a QUANT grid.
VARIANTS["water2"] = dict(VARIANTS["water"], NAME="drift4w2", NOISE=0.005, FLICKER_STD=0.3,
                          AR_STD=0.1, AR_LAG100=0.5, QUANT=0.02)
FLICKER_STD = None                # None: burst noise std = FLICKER * NOISE
AR_STD = 0.0
AR_LAG100 = 0.5
QUANT = None
TREND_PP = None                   # None: trend sized by SLOPE_LAG_SIGMA (drift4, drift4s)
OFFSET_RANGE = None               # None: every channel shifts by OFFSET
FLICKER = None                    # None: event noise unchanged
STEPS = 0
STEP_RANGE = (0.0, 0.0)
if len(sys.argv) > 1:
    globals().update(VARIANTS[sys.argv[1]])


def trend_coeffs(rng: np.random.Generator, deg: int) -> list[float]:
    """Polynomial in the row index whose slope is +-P_deg(2t/L - 1), peaking at
    the drawn SLOPE_LAG_SIGMA."""
    from numpy.polynomial import legendre as Le, Polynomial
    b = np.zeros(deg + 1); b[deg] = rng.choice([-1.0, 1.0])
    target = rng.uniform(*SLOPE_LAG_SIGMA) * NOISE / LAG     # peak |slope| per row
    L = float(LENGTH)
    # slope(t) = target * P(x), x = 2t/L - 1 (|P| peaks at 1 on [-1, 1]);
    # trend(t) = integral of slope dt = target * L/2 * integral P dx
    Px = Polynomial(Le.leg2poly(Le.legint(b, lbnd=-1))) * (target * L / 2)
    Pt = Px(Polynomial([-1.0, 2.0 / L]))          # substitute x = 2t/L - 1
    return [float(c) for c in Pt.coef]


def draw_trends(rng):
    degs = list(rng.permutation(SLOPE_DEGREES))
    cs = [trend_coeffs(rng, int(d)) for d in degs]
    if TREND_PP is not None:                      # rescale to TREND_PP peak-to-peak, same shape
        t = np.arange(LENGTH, dtype=float)
        for i, c in enumerate(cs):
            v = np.polynomial.Polynomial(c)(t)
            cs[i] = [float(x) * TREND_PP / float(v.max() - v.min()) for x in c]
    return cs, [int(d) for d in degs]


def layout(rng):
    ev, tries = [], 0
    while len(ev) < N_EVENTS:
        tries += 1
        if tries > 100_000:
            raise SystemExit("cannot place the events")
        n = int(rng.integers(EVENT_LEN[0], EVENT_LEN[1] + 1))
        pos = int(rng.integers(PREFIX + MARGIN, LENGTH - MARGIN - n - JITTER))
        if any(pos < e["pos"] + e["len"] + JITTER + MIN_GAP and e["pos"] < pos + n + JITTER + MIN_GAP
               for e in ev):
            continue
        ev.append({"pos": pos, "len": n, "sign": int(rng.choice([-1, 1])),
                   "onsets": [pos + int(rng.integers(0, JITTER + 1)) for _ in range(CHANNELS)]})
    ev = sorted(ev, key=lambda e: e["pos"])
    if OFFSET_RANGE is not None:                  # drawn after placement: drift4/drift4s unchanged
        for e in ev:
            e["amps"] = [float(rng.choice([-1, 1]) * rng.uniform(*OFFSET_RANGE)) for _ in range(CHANNELS)]
    return ev


def draw_steps(rng, ev):
    """STEPS unlabelled level steps per channel in the detect region, away from
    events; channel ch steps inside its own 1/CHANNELS slice of the detect region,
    so no two channels step together (that alone pushed |rho| past RHO_MAX)."""
    steps = []
    part = (LENGTH - PREFIX) // CHANNELS
    for ch in range(CHANNELS):
        for _ in range(STEPS):
            while True:
                pos = int(rng.integers(PREFIX + ch * part + MARGIN, PREFIX + (ch + 1) * part - MARGIN))
                if all(abs(pos - e["pos"]) > 2 * MIN_GAP for e in ev):
                    break
            steps.append({"channel": ch, "pos": pos,
                          "size": float(rng.choice([-1, 1]) * rng.uniform(*STEP_RANGE))})
    return steps


def config(cs, ev):
    return {"timeseries": [{
        "name": NAME, "length": LENGTH, "channels": CHANNELS,
        "base-oscillations": [
            {"kind": "sine", "frequency": 100.0 / p, "amplitude": AMP_SINE, "variance": NOISE / AMP_SINE,
             "trend": {"kind": "polynomial", "polynomial": c, "variance": 0.0}}
            for c, p in zip(cs, PERIODS)],
        "anomalies": [{"exact-position": e["onsets"][ch], "length": e["len"], "channel": ch,
                       "kinds": [{"kind": "mean", "offset": e["amps"][ch] if "amps" in e else e["sign"] * OFFSET}]
                                + ([{"kind": "variance", "variance": FLICKER_STD or FLICKER * NOISE}] if FLICKER else [])}
                      for e in ev for ch in range(CHANNELS)],
    }]}


def main() -> int:
    rng = np.random.default_rng(SEED)
    cs, degs = draw_trends(rng)
    ev = layout(rng)
    steps = draw_steps(rng, ev) if STEPS else []
    cfg = config(cs, ev)
    cp = HERE / "original" / f"{NAME}.yaml"
    cp.write_text(yaml.safe_dump(cfg, sort_keys=False))
    out = HERE / "original" / "gutentag_output"
    out.mkdir(exist_ok=True)
    subprocess.run([str(VENV), "-m", "gutenTAG", "--config-yaml", str(cp), "--output-dir", str(out),
                    "--seed", str(SEED)], check=True, capture_output=True, cwd=Path.home())
    # convert.convert() caps every file at 65,535 rows, but that cap is the
    # ap_uint<16> TRAIN/CALIB counter: it binds the training prefix, not the
    # detect region (water's is 88,652 rows). Same int32 mapping and checks,
    # the row cap applied to the prefix only.
    raw, lab = convert.read_gt(out / NAME / "test.csv")
    for st in steps:                              # level steps: added after GutenTAG, not labelled
        raw[st["pos"]:, st["channel"]] += st["size"]
    if AR_STD:                                    # smooth AR(1) wander, drawn after everything else
        from scipy.signal import lfilter
        phi = AR_LAG100 ** (1 / 100)
        e = rng.standard_normal((LENGTH, CHANNELS)) * AR_STD * np.sqrt(1 - phi ** 2)
        e[0] = rng.standard_normal(CHANNELS) * AR_STD           # start in the stationary state
        raw += lfilter([1.0], [1.0, -phi], e, axis=0)
    if QUANT:                                     # sensor resolution: hold values on a grid
        raw = np.round(raw / QUANT) * QUANT
    _, full_v, offs = convert.to_int(raw[:PREFIX], raw)
    errs = [e for e in convert.check(NAME, full_v[:PREFIX], full_v) if not e.startswith(f"{NAME}/test:") or "value" in e]
    if errs:
        raise SystemExit("\n".join(errs))
    full = np.column_stack([full_v, lab.astype(np.int64)])
    meta = {"name": NAME, "channels": CHANNELS, "rows": LENGTH, "scale": convert.SCALE, "offsets": offs,
            "seed": SEED, "events": ev, "trend_coeffs": cs, "steps": steps, "slope_degrees": degs, "periods": PERIODS}
    meta.update(convert.covariates(raw[:PREFIX], raw, lab))
    X, y = full[:, :CHANNELS], full[:, CHANNELS]

    # ── checks fixed with the settings above ──
    assert len(full) == LENGTH
    assert y[:PREFIX].sum() == 0, "prefix must be clean"
    segs = convert.segments(y.astype(bool))
    assert len(segs) == N_EVENTS, f"{len(segs)} labelled segments, want {N_EVENTS}"
    for e in ev:
        assert max(e["onsets"]) - min(e["onsets"]) <= JITTER
    rho = np.corrcoef(X.T.astype(float))
    rmax = float(np.abs(rho[np.triu_indices(CHANNELS, 1)]).max())
    assert rmax < RHO_MAX, f"measured |rho| {rmax:.3f}"
    for c in cs if TREND_PP is None else []:
        s = np.abs(np.polynomial.Polynomial(c).deriv()(np.arange(LENGTH))).max() * LAG / NOISE
        assert SLOPE_LAG_SIGMA[0] - 1e-6 <= s <= SLOPE_LAG_SIGMA[1] + 1e-6, s

    np.savetxt(HERE / "processed" / f"{NAME}_prefix.csv", full[:PREFIX], fmt="%d", delimiter=",")
    np.savetxt(HERE / "processed" / f"{NAME}_detect.csv", full[PREFIX:], fmt="%d", delimiter=",")
    meta.update({"prefix_rows": PREFIX, "detect_rows": LENGTH - PREFIX, "rho_matrix": rho.round(3).tolist(),
                 "anomalous_rows_detect": int(y[PREFIX:].sum())})
    (HERE / "processed" / f"{NAME}.meta.json").write_text(json.dumps(meta, indent=2))
    print(f"{LENGTH} rows: prefix {PREFIX}, detect {LENGTH - PREFIX} with {int(y.sum())} anomalous "
          f"({100 * y[PREFIX:].mean():.2f} %), {len(segs)} events; max |rho| {rmax:.3f}")
    print("rho\n", rho.round(3))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

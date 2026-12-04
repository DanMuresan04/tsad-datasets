#!/usr/bin/env python3
"""GutenTAG CSV -> project format, plus the covariates that explain the results.

The engine reads headerless rows of N non-negative int32 columns followed by a
0/1 label (`HLS/tb_sweep.cpp:99-110`). GutenTAG writes
`timestamp,value-0..value-(N-1),is_anomaly` as float64, frequently negative, so
every dataset needs an affine map into that format.

Scaling
-------
Per channel:  v_int = round((v - offset_i) * 65536),  clipped to [0, 2^31-1]

`offset_i` is the joint minimum over the train and test file minus a margin.
Taking it jointly is NOT leakage: every binning decision the engine makes is on
`v - center` (`hbos_math.h:50-81`), so a per-channel additive constant cancels
exactly and cannot change a single verdict. The joint minimum is used only so
that no test value clips at zero. The scale is a fixed 65536 for every dataset,
so the ratio the log-linear binning actually sees is untouched.

Hard limits enforced here (each is a silent-corruption trap otherwise):
  * 0 <= v < 2^31            the label rides bit 31 of the LAST channel
                             (`hbos_types.h:90`), so a value with bit 31 set is
                             read back as a spurious anomaly label
  * rows < 65536             train_count/calib_count are ap_uint<16> and wrap
  * deviations >> 32 LSB     below that, integer truncation and not the 1/32
                             relative bin resolution controls the address

Covariates written to <name>.meta.json
--------------------------------------
  mad                 median absolute deviation, per channel
  dyn_med             median|dv| / MAD          how fast the carrier moves
  spike_gate          p99.9(|dv|) / MAD         where the delta term arms, in
                                                MAD units: an anomaly must jump
                                                more than this in ONE sample to
                                                earn the 5632 spike penalty
  anom_amp            |mean(inside span) - mean(outside)| / MAD, per channel
  rho                 measured pairwise correlation between channels
  segments            contiguous anomalous runs taken from is_anomaly itself,
                      never from `contamination x 10000`
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
GT_ROOT = Path.home() / "Desktop" / "GutenTAG"
SCALE = 65536
INT32_MAX = 2**31 - 1
MAX_ROWS = 65535          # ap_uint<16> train_count / calib_count
MIN_DEV_LSB = 32 * 10     # 10x the point where bin resolution stops dominating


# ---------------------------------------------------------------- reading ---
def read_gt(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Return (values [rows, channels] float64, labels [rows] bool)."""
    df = pd.read_csv(path)
    vals = df.filter(like="value-").to_numpy(dtype=np.float64)
    lab = df["is_anomaly"].to_numpy(dtype=np.float64).astype(bool)
    return vals, lab


def segments(lab: np.ndarray) -> list[tuple[int, int]]:
    """Contiguous anomalous runs as [start, end) pairs, from the label column."""
    out, i, n = [], 0, len(lab)
    while i < n:
        if lab[i]:
            j = i
            while j < n and lab[j]:
                j += 1
            out.append((int(i), int(j)))
            i = j
        else:
            i += 1
    return out


# ------------------------------------------------------------- covariates ---
def covariates(train: np.ndarray, test: np.ndarray, lab: np.ndarray) -> dict:
    nch = train.shape[1]
    mad, dyn_med, gate, amp = [], [], [], []
    for c in range(nch):
        v = train[:, c]
        m = float(np.median(np.abs(v - np.median(v))))
        d = np.abs(np.diff(v))
        mad.append(m)
        dyn_med.append(float(np.median(d) / m) if m > 0 else float("inf"))
        gate.append(float(np.quantile(d, 0.999) / m) if m > 0 else float("inf"))
        # anomaly amplitude measured LOCALLY: the span against the 500 rows on
        # either side of it, so a global trend in the base does not masquerade
        # as a level shift.
        t = test[:, c]
        devs = []
        for s, e in segments(lab):
            lo, hi = max(0, s - 500), min(len(t), e + 500)
            ctx = np.concatenate([t[lo:s], t[e:hi]])
            if len(ctx) and m > 0:
                devs.append(abs(float(t[s:e].mean() - ctx.mean())) / m)
        amp.append(float(np.mean(devs)) if devs else 0.0)
    rho = np.corrcoef(train.T) if nch > 1 else np.array([[1.0]])
    off = rho[np.triu_indices_from(rho, 1)] if nch > 1 else np.array([1.0])
    return {
        "mad": mad,
        "dyn_med": dyn_med,
        "spike_gate": gate,
        "anom_amp": amp,
        "rho_min": float(off.min()),
        "rho_max": float(off.max()),
        "rho_mean": float(off.mean()),
    }


# ------------------------------------------------------------- conversion ---
def to_int(train: np.ndarray, test: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[float]]:
    nch = train.shape[1]
    offs = []
    tr_i = np.zeros(train.shape, dtype=np.int64)
    te_i = np.zeros(test.shape, dtype=np.int64)
    for c in range(nch):
        lo = min(train[:, c].min(), test[:, c].min())
        span = max(train[:, c].max(), test[:, c].max()) - lo
        off = lo - 0.01 * span - 1e-9
        offs.append(float(off))
        tr_i[:, c] = np.clip(np.rint((train[:, c] - off) * SCALE), 0, INT32_MAX)
        te_i[:, c] = np.clip(np.rint((test[:, c] - off) * SCALE), 0, INT32_MAX)
    return tr_i, te_i, offs


def check(name: str, tr_i: np.ndarray, te_i: np.ndarray) -> list[str]:
    errs = []
    for tag, a in (("train", tr_i), ("test", te_i)):
        if a.min() < 0 or a.max() > INT32_MAX:
            errs.append(f"{name}/{tag}: value out of [0,2^31): {a.min()}..{a.max()}")
        if len(a) > MAX_ROWS:
            errs.append(f"{name}/{tag}: {len(a)} rows exceeds the ap_uint<16> cap {MAX_ROWS}")
    # deviation floor: the engine bins |v-center| with 1/32 relative resolution,
    # so the typical spread must sit well above a handful of LSBs.
    for c in range(tr_i.shape[1]):
        v = tr_i[:, c].astype(np.float64)
        spread = float(np.median(np.abs(v - np.median(v))))
        if spread < MIN_DEV_LSB:
            errs.append(f"{name}: channel {c} MAD is only {spread:.1f} LSB "
                        f"(< {MIN_DEV_LSB}); quantization would dominate binning")
    return errs


def write_rows(path: Path, vals: np.ndarray, lab: np.ndarray) -> None:
    df = pd.DataFrame(vals)
    df["label"] = lab.astype(np.int64)
    df.to_csv(path, index=False, header=False)


def convert(name: str, train_src: Path, test_src: Path, outdir: Path,
            extra: dict | None = None) -> dict:
    tr, tr_lab = read_gt(train_src)
    te, te_lab = read_gt(test_src)
    if tr.shape[1] != te.shape[1]:
        raise SystemExit(f"{name}: channel mismatch {tr.shape[1]} vs {te.shape[1]}")
    tr_i, te_i, offs = to_int(tr, te)
    errs = check(name, tr_i, te_i)
    if errs:
        raise SystemExit("\n".join(errs))

    outdir.mkdir(parents=True, exist_ok=True)
    write_rows(outdir / f"{name}_train.csv", tr_i, tr_lab)
    write_rows(outdir / f"{name}_test.csv", te_i, te_lab)

    segs = segments(te_lab)
    meta = {
        "name": name,
        "channels": int(tr.shape[1]),
        "rows_train": int(len(tr_i)),
        "rows_test": int(len(te_i)),
        "n_anomalous_rows": int(te_lab.sum()),
        "n_events": len(segs),
        "segments": segs,
        "train_has_anomalies": bool(tr_lab.any()),
        "scale": SCALE,
        "offsets": offs,
    }
    meta.update(covariates(tr, te, te_lab))
    if extra:
        meta.update(extra)
    (outdir / f"{name}.meta.json").write_text(json.dumps(meta, indent=2))
    return meta


# ------------------------------------------------------- official datasets ---
def overview_index() -> dict:
    import yaml
    ts = yaml.safe_load((GT_ROOT / "overview.yaml").read_text())["generated-timeseries"]
    idx = {}
    for t in ts:
        kinds, chans = set(), set()
        for a in (t.get("anomalies") or []):
            for k in (a.get("kinds") or []):
                kinds.add(k.get("kind"))
            chans.add(a.get("channel", 0))
        idx[t["name"]] = {
            "base": t["base-oscillation"]["kind"],
            "kind": sorted(kinds)[0] if len(kinds) == 1 else "+".join(sorted(kinds)),
            "channels_declared": t.get("channels", 1),
            "anomaly_channels": sorted(chans),
            "k": len(chans),
        }
    return idx


def official_names() -> list[str]:
    return sorted(p.name for p in GT_ROOT.iterdir()
                  if p.is_dir() and "-channels-" in p.name)


def do_official(outdir: Path) -> int:
    idx = overview_index()
    rows = []
    for name in official_names():
        d = GT_ROOT / name
        info = dict(idx.get(name, {}))
        info["source"] = "official"
        meta = convert(name, d / "train_no_anomaly.csv", d / "test.csv", outdir, info)
        rows.append(meta)
        print(f"{name:32s} N={meta['channels']:3d} k={meta.get('k','?'):>2} "
              f"kind={meta.get('kind','?'):10s} events={meta['n_events']:3d} "
              f"rows+={meta['n_anomalous_rows']:5d} "
              f"gate={np.mean(meta['spike_gate']):6.3f} "
              f"amp={np.mean(meta['anom_amp']):6.3f} "
              f"rho={meta['rho_mean']:+.3f}")
    print(f"\n{len(rows)} official datasets -> {outdir}")
    return 0


# ---------------------------------------------------------------- selftest ---
def do_selftest(outdir: Path) -> int:
    bad = 0
    for meta_p in sorted(outdir.glob("*.meta.json")):
        meta = json.loads(meta_p.read_text())
        name = meta["name"]
        for tag, n_expected in (("train", meta["rows_train"]), ("test", meta["rows_test"])):
            p = outdir / f"{name}_{tag}.csv"
            a = np.loadtxt(p, delimiter=",", dtype=np.int64)
            if a.ndim == 1:
                a = a[None, :]
            if a.shape[0] != n_expected:
                print(f"FAIL {name}/{tag}: {a.shape[0]} rows, expected {n_expected}")
                bad += 1
            if a.shape[1] != meta["channels"] + 1:
                print(f"FAIL {name}/{tag}: {a.shape[1]} columns, "
                      f"expected {meta['channels'] + 1}")
                bad += 1
            v, lab = a[:, :-1], a[:, -1]
            if v.min() < 0 or v.max() > INT32_MAX:
                print(f"FAIL {name}/{tag}: values out of range")
                bad += 1
            if tag == "test":
                if int(lab.sum()) != meta["n_anomalous_rows"]:
                    print(f"FAIL {name}/test: {int(lab.sum())} positives, "
                          f"expected {meta['n_anomalous_rows']}")
                    bad += 1
                if segments(lab.astype(bool)) != [tuple(s) for s in meta["segments"]]:
                    print(f"FAIL {name}/test: event segments differ after round-trip")
                    bad += 1
            else:
                if lab.sum() and not meta["train_has_anomalies"]:
                    print(f"FAIL {name}/train: unexpected positives")
                    bad += 1
    print("self-test: FAILURES" if bad else "self-test: all files round-trip cleanly")
    return 1 if bad else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["official", "self-test"])
    ap.add_argument("--outdir", type=Path, default=None)
    a = ap.parse_args()
    out = a.outdir or (HERE / ("official/data" if a.mode == "official" else "official/data"))
    return do_official(out) if a.mode == "official" else do_selftest(out)


if __name__ == "__main__":
    sys.exit(main())

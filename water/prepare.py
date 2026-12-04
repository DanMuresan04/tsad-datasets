#!/usr/bin/env python3
"""Reproduce the Water board files from the GECCO 2017 original.

    python3 prepare.py                 # writes processed/
    python3 prepare.py --verify DIR    # also byte-compare with DIR/{training,test}/water_quality/

Recipe (bit-exact against the files used in the ACM paper):
  1. original/water_quality.csv: 122,334 rows, 1-min samples, 9 sensors + EVENT
  2. drop every row with a NaN in one of the four selected channels -> 110,815 rows
     (three more rows have a NaN only in Tp or Cl and are kept)
  3. keep pH, Redox, Leit, Cl_2 (top-4 features, Sebestyen 2021)
  4. value -> round(value * 65536) as int32 (non-negative: the label lives in bit 127 of the DDR row)
  5. label = 1 where EVENT is TRUE
  6. split in time order at row 22,163: prefix (training) / detect (test)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fpgacsv  # noqa: E402

SENSORS = ["Tp", "Cl", "pH", "Redox", "Leit", "Trueb", "Cl_2", "Fm", "Fm_2"]
CHANNELS = ["pH", "Redox", "Leit", "Cl_2"]
SCALE = 65536
SPLIT = 22163
OUT = HERE / "processed"
FILES = {"prefix": ("training", "water_fullrate_prefix.csv"),
         "detect": ("test", "water_fullrate_detect.csv")}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", type=Path, default=HERE / "original" / "water_quality.csv")
    ap.add_argument("--verify", type=Path, metavar="DIR", help="licenta/datasets directory holding the shipped files")
    a = ap.parse_args()

    df = pd.read_csv(a.source, low_memory=False)
    if str(df.columns[0]).startswith("Unnamed"):
        df = df.drop(columns=[df.columns[0]])          # R row index
    n_raw = len(df)
    df = df.dropna(subset=CHANNELS).reset_index(drop=True)
    print(f"raw rows {n_raw:,}; after NaN drop {len(df):,}")
    values = np.rint(df[CHANNELS].to_numpy(dtype=float) * SCALE).astype(np.int64)
    labels = (df["EVENT"].astype(str).str.strip().str.upper() == "TRUE").to_numpy().astype(np.int64)

    parts = {"prefix": (values[:SPLIT], labels[:SPLIT]), "detect": (values[SPLIT:], labels[SPLIT:])}
    ok = True
    for part, (v, l) in parts.items():
        sub, name = FILES[part]
        out = OUT / name
        fpgacsv.write(out, v, l)
        print(" ", fpgacsv.describe(out), "sha256", fpgacsv.sha256(out)[:12])
        if a.verify:
            ref = a.verify / sub / "water_quality" / name
            status = fpgacsv.compare(out, ref)
            ok &= status != "DIFFERENT"
            print("    verify vs", ref, "->", status)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

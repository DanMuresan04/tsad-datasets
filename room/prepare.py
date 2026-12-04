#!/usr/bin/env python3
"""Reproduce the Room board files from the UCI Occupancy Detection originals.

    python3 prepare.py                  # downloads the UCI zip if needed, writes processed/
    python3 prepare.py --verify DIR     # also byte-compare with DIR/{training,test}/room_occupancy/

Recipe (bit-exact against the files used in the ACM paper):
  1. UCI dataset 357: datatraining.txt (8,143 rows), datatest.txt (2,665), datatest2.txt (9,752), 1-min samples
  2. keep Temperature, Humidity, Light, CO2 (HumidityRatio dropped)
  3. value -> round(value * 1000) as int32
  4. label = Occupancy (1 = occupied, the class treated as anomalous)
  5. original split kept: train = datatraining; test = datatest followed by datatest2
"""
from __future__ import annotations

import argparse
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fpgacsv  # noqa: E402

UCI_URL = "https://archive.ics.uci.edu/static/public/357/occupancy+detection.zip"
RAW = HERE / "original"
OUT = HERE / "processed"
PARTS = [("train", "datatraining.txt", "datatraining_stripped.csv", "training"),
         ("test", "datatest.txt", "datatest_stripped.csv", "test"),
         ("test2", "datatest2.txt", "datatest2_stripped.csv", "test")]
COMBINED = ("datatest_combined_stripped.csv", "test")
CHANNELS = ["Temperature", "Humidity", "Light", "CO2"]
SCALE = 1000


def ensure_raw() -> None:
    missing = [src for _, src, _, _ in PARTS if not (RAW / src).exists()]
    if not missing:
        return
    RAW.mkdir(parents=True, exist_ok=True)
    z = RAW / "occupancy_detection.zip"
    if not z.exists():
        print("downloading", UCI_URL)
        urllib.request.urlretrieve(UCI_URL, z)
    with zipfile.ZipFile(z) as zf:
        for member in zf.namelist():
            name = Path(member).name
            if name in missing:
                (RAW / name).write_bytes(zf.read(member))
                print("extracted", name)


def convert(path: Path):
    df = pd.read_csv(path)                 # the unnamed R row index becomes the DataFrame index
    if str(df.columns[0]).startswith("Unnamed"):
        df = df.drop(columns=[df.columns[0]])
    values = np.rint(df[CHANNELS].to_numpy(dtype=float) * SCALE).astype(np.int64)
    labels = df["Occupancy"].to_numpy().astype(np.int64)
    return values, labels


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--verify", type=Path, metavar="DIR", help="licenta/datasets directory holding the shipped files")
    a = ap.parse_args()

    ensure_raw()
    built = {}
    for part, src, dst, _ in PARTS:
        built[part] = convert(RAW / src)
    built["combined"] = (np.concatenate([built["test"][0], built["test2"][0]]),
                         np.concatenate([built["test"][1], built["test2"][1]]))

    outputs = [(part, dst, sub) for part, _, dst, sub in PARTS] + [("combined", *COMBINED)]
    ok = True
    for part, dst, sub in outputs:
        v, l = built[part]
        out = OUT / dst
        fpgacsv.write(out, v, l)
        print(" ", fpgacsv.describe(out), "sha256", fpgacsv.sha256(out)[:12])
        if a.verify:
            ref = a.verify / sub / "room_occupancy" / dst
            status = fpgacsv.compare(out, ref)
            ok &= status != "DIFFERENT"
            print("    verify vs", ref, "->", status)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

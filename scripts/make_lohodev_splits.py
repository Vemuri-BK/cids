"""Leave-one-hospital-out split on the DEVELOPMENT data only (the official test set is never used).

configs/splits.csv is not changed. Writes configs/splits_lohodev.csv = splits.csv + one column per hospital H:
    lohodev_<H> = 'heldout'   development patients (official train split) of H        -> evaluated only
                  'train'     development patients of the other hospitals, our split = train
                  'val'       development patients of the other hospitals, our split = val (model selection)
                  'excluded'  every official test patient (all hospitals)                  -> never read
(The older loco_<H> columns put official test patients of the other hospitals into training; not used here.)

Usage:  python scripts/make_lohodev_splits.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
HOSPITALS = ["DUKE", "ISPY1", "ISPY2", "NACT"]


def lohodev(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    hosp = df.cache_id.str.split("_").str[0].str.upper()
    if set(hosp) - set(HOSPITALS):
        raise SystemExit(f"unknown hospitals: {sorted(set(hosp) - set(HOSPITALS))}")
    for h in HOSPITALS:
        df[f"lohodev_{h}"] = ["excluded" if s == "test" else ("heldout" if c == h else s)
                              for s, c in zip(df.split, hosp)]
    return df


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default=str(ROOT / "configs" / "splits.csv"))
    ap.add_argument("--out", default=str(ROOT / "configs" / "splits_lohodev.csv"))
    a = ap.parse_args(argv)
    df = lohodev(pd.read_csv(a.splits))
    assert set(df.split) <= {"train", "val", "test"}
    for h in HOSPITALS:
        c = df[f"lohodev_{h}"]
        assert not ((df.split == "test") & (c != "excluded")).any()
        print(f"lohodev_{h}: " + ", ".join(f"{k} {v}" for k, v in c.value_counts().sort_index().items()))
    df.to_csv(a.out, index=False)
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()

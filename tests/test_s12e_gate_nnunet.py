import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import s12e_gate_nnunet as E  # noqa: E402


def test_analyse(tmp_path):
    m, nm, rv = [], [], []
    for i in range(100):
        c = f"p{i:03d}"
        e = 35.0
        s_d = 60.0 if i < 20 else 34.0              # 20 S category errors
        n_d = 36.0 if i < 10 else (60.0 if (10 <= i < 20 or 50 <= i < 55) else 34.0)   # N fixes 10, wrong on 5 others
        m += [dict(split="train_oof", cache_id=c, mask="expert", diameter_mm=e, volume_ml=5, n_lesions=1, dice=1.0),
              dict(split="train_oof", cache_id=c, mask="auto", diameter_mm=s_d, volume_ml=5, n_lesions=1, dice=0.7)]
        nm.append(dict(hospital="nnunet_oof", cache_id=c, arm="transfer", diameter_mm=n_d, volume_ml=5, n_lesions=1,
                       dice=0.7))
        rv.append(dict(cache_id=c, risk_baseline=1.0 - i / 100 if i >= 15 else 0.0))   # QC misses first 15
    pd.DataFrame(m).to_csv(tmp_path / "m.csv", index=False)
    pd.DataFrame(rv).to_csv(tmp_path / "rv.csv", index=False)
    out = tmp_path / "o"; out.mkdir()
    pd.DataFrame(nm).to_csv(out / "nnunet_measures.csv", index=False)
    E.main(["--step", "analyse", "--s5a_measures", str(tmp_path / "m.csv"), "--s3n", str(tmp_path / "rv.csv"),
            "--out", str(out)])
    v = json.loads((out / "verdict.json").read_text())
    assert v["category_S"] == 0.8 and v["N_right_where_S_wrong"] == 10 and v["category_oracle_pick_better"] == 0.9
    assert v["flag_count"] == 15 and abs(v["flag_recall_S_errors"] - 0.5) < 1e-9
    assert v["G1"] and v["decision"].startswith("GO" if v["G2"] else "NO-GO")


def test_case_file(tmp_path):
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "p1.npz").write_bytes(b"x")
    assert E.case_file(tmp_path, "p1").name == "p1.npz"

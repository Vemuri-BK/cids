import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import s11h_click_robustness as H  # noqa: E402
import s11i_caliper_robustness as I  # noqa: E402


def test_end_to_end(tmp_path):
    s3v, s5a, nni, q, ck, dia = [], [], [], [], [], []
    for i in range(30):
        c = f"p{i:02d}"
        wrong = i < 10                       # automatic size wrong category (12 mm vs expert 30 mm)
        s3v.append(dict(split="train_oof", cache_id=c, click="deep", B_dice=0.8, B_ml=5.0))
        s5a += [dict(split="train_oof", cache_id=c, mask="auto", volume_ml=5.0, diameter_mm=12.0 if wrong else 30.0,
                     n_lesions=1),
                dict(split="train_oof", cache_id=c, mask="expert", volume_ml=10.0, diameter_mm=30.0, n_lesions=1)]
        dia.append(dict(split="train_oof", cache_id=c, d3d=30.0, d_axial=30.0 if i % 2 else 18.0))
        q.append(dict(cache_id=c, current=int(i < 10), D=int(i < 6), dual_max=int(i < 8)))
        for v in H.VARIANTS:
            for rep in range(1 if v == "deep" else H.REPEATS):
                ck.append(dict(cache_id=c, variant=v, rep=rep, cn_dist_mm=0.0, cn_dice=0.85, cn_ml=9.0,
                               cn_diam=14.0 if i < 5 else 31.0, cn_touch=1))   # click fixes half of the wrong ones
    for n, r in (("s3v", s3v), ("s5a", s5a), ("q", q), ("ck", ck), ("dia", dia)):
        pd.DataFrame(r).to_csv(tmp_path / f"{n}.csv", index=False)
    pd.DataFrame(columns=["split", "cache_id", "mask", "dice", "volume_ml", "diameter_mm"]).to_csv(
        tmp_path / "nni.csv", index=False)
    out = tmp_path / "o"
    I.main(["--s3v", str(tmp_path / "s3v.csv"), "--s5a", str(tmp_path / "s5a.csv"), "--s5m", str(tmp_path / "nni.csv"),
            "--s6b", str(tmp_path / "dia.csv"), "--queues", str(tmp_path / "q.csv"), "--clicks",
            str(tmp_path / "ck.csv"), "--out", str(out)])
    s = pd.read_csv(out / "summary.csv")
    r = s[s.reference == "R3D"]
    assert r[r.help == "none"].cat_ok.iloc[0] == 20 / 30
    assert r[(r.queue == "current") & (r.help == "click")].cat_ok.iloc[0] == 25 / 30
    c3 = r[(r.queue == "current") & (r.help == "caliper 3D") & (r.sd == 0) & (r.bias == 0)].cat_ok.iloc[0]
    c2 = r[(r.queue == "current") & (r.help == "caliper 2D") & (r.sd == 0) & (r.bias == 0)].cat_ok.iloc[0]
    assert c3 == 1.0 and c2 == 25 / 30          # 2D axial 18 mm -> T1 for the even patients in the queue
    v = json.loads((out / "verdict.json").read_text())
    assert "K1_holds" in v and v["break_even_sd"]["R3D/current/3D"] is not None

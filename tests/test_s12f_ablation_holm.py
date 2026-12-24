import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import s12f_ablation_holm as H  # noqa: E402


def test_holm():
    adj = H.holm([0.01, 0.04, 0.03])
    assert np.allclose(adj, [0.03, 0.06, 0.06])


def test_end_to_end(tmp_path):
    rng = np.random.default_rng(0)
    n = 200
    ids = pd.Index([f"p{i:03d}" for i in range(n)], name="cache_id")
    j = np.clip(rng.normal(0.75, 0.2, n), 0, 1)
    pd.DataFrame(dict(B0_rad=j, largest=j - 0.05, lr_all=j + rng.normal(0, 0.01, n), perfect=j + 0.03),
                 index=ids).to_csv(tmp_path / "a2.csv")
    pd.DataFrame(dict(split="train_oof", cache_id=ids, B0_rad_dice=j, B0_dice=j - 0.01, minus_shape_dice=j,
                      plus_texture_dice=j - 0.02)).to_csv(tmp_path / "s5l.csv", index=False)
    pd.DataFrame(dict(split="train_oof", cache_id=ids, B0_rad_dice=j, B0_dice=j - 0.01,
                      minus_prob_dice=j - 0.03)).to_csv(tmp_path / "f.csv", index=False)
    fail = (j < 0.1).astype(int); fail[:20] = 1
    risk = rng.random(n); risk[:20] += 2
    pd.DataFrame(dict(current=risk, D=risk, fail01=fail), index=ids).to_csv(tmp_path / "rk.csv")
    cur = H.review(risk, ids.to_numpy(), 0.10)
    pd.DataFrame(dict(current=cur.astype(int), D=cur.astype(int), dual_max=cur.astype(int)), index=ids).to_csv(
        tmp_path / "q.csv")
    g = {k: pd.DataFrame(dict(fail01=f), index=ids) for k, f in
         (("none", fail), ("current", np.r_[np.zeros(15, int), fail[15:]]), ("D", np.r_[np.zeros(18, int), fail[18:]]),
          ("dual_max", np.r_[np.zeros(17, int), fail[17:]]))}
    pd.concat(g, axis=1).to_csv(tmp_path / "g.csv")
    out = tmp_path / "o"
    H.main(["--a2", str(tmp_path / "a2.csv"), "--s5l", str(tmp_path / "s5l.csv"), "--s11f", str(tmp_path / "f.csv"),
            "--risks", str(tmp_path / "rk.csv"), "--queues", str(tmp_path / "q.csv"), "--s11g", str(tmp_path / "g.csv"),
            "--out", str(out)])
    df = pd.read_csv(out / "ablation_holm.csv")
    r = df[df.comparison == "jury - largest"].iloc[0]
    assert abs(r["diff"] - 0.05) < 1e-9 and r.holds_after_holm
    assert not df[df.comparison == "jury - lr_all"].iloc[0].holds_after_holm
    assert (df.p_holm >= df.p - 1e-12).all()
    s = json.loads((out / "summary.json").read_text())
    assert "F5 QC after one click (10%)" in s

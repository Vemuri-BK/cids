import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import s13ab_click_benefit as B  # noqa: E402


def test_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setattr(B, "N_Q", 10)
    n = 100
    ids = [f"p{i:03d}" for i in range(n)]
    before = np.full(n, 0.8); before[:12] = 0.0; before[12:20] = 0.4
    cn_d = np.zeros(n); cn_d[:3] = 9.0                         # 3 need nnInteractive
    cn_dice = np.full(n, 0.78); cn_dice[:12] = 0.85; cn_dice[12:20] = 0.82; cn_dice[90:] = 0.5   # 10 harmful
    oc = pd.DataFrame(dict(split="train_oof", cache_id=ids, click="deep", B_dice=before, Cn_dice=cn_dice, cn_dist_mm=cn_d))
    oc.to_csv(tmp_path / "s3v.csv", index=False)
    pd.DataFrame([dict(split="train_oof", cache_id="p000", mask="nni_post1", dice=0.7)]).to_csv(tmp_path / "nni.csv", index=False)
    risk = np.linspace(1, 0, n)
    fail = (before < 0.1).astype(int)
    pd.DataFrame(dict(current=risk, D=risk, dual_max=risk, fail01=fail, persistent=np.r_[np.ones(4, int), np.zeros(n - 4, int)],
                      jury_created=np.r_[np.zeros(4, int), np.ones(8, int), np.zeros(n - 12, int)]),
                 index=pd.Index(ids, name="cache_id")).to_csv(tmp_path / "rk.csv")
    qsel = (np.arange(n) < 10).astype(int)
    pd.DataFrame(dict(current=qsel, D=qsel, dual_max=qsel), index=pd.Index(ids, name="cache_id")).to_csv(tmp_path / "q.csv")
    out = tmp_path / "o"
    B.main(["--s3v", str(tmp_path / "s3v.csv"), "--s5m", str(tmp_path / "nni.csv"), "--risks", str(tmp_path / "rk.csv"),
            "--queues", str(tmp_path / "q.csv"), "--out", str(out)])
    m = pd.read_csv(out / "mechanism.csv").set_index("mechanism")
    assert m.loc["all", "unknown"] == 2 and m.loc["all", "harmful"] == 10 and m.loc["persistent", "via_nnInteractive"] == 1
    qt = pd.read_csv(out / "queues.csv").set_index("queue")
    assert qt.loc["no click", "fail01"] == 12
    assert qt.loc["D", "fail01"] == 4 and qt.loc["D", "unknown_in_queue"] == 2      # p001, p002 unknown; p010, p011 outside
    assert qt.loc["oracle max rescue", "fail01"] == 2                               # 10 rescuable, queue 10
    v = json.loads((out / "verdict.json").read_text())
    assert qt.loc["oracle max gain", "harmful_in_queue"] == 0 and qt.loc["everyone (1,080)", "harmful_in_queue"] == 10
    assert "decision" in v and set(v["spearman_risk_vs_gain"]) == {"current", "D", "dual_max"}

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import s8a_mask_metrics as M  # noqa: E402


def test_arms_and_metrics():
    lab = np.zeros((40, 40, 40), np.int32)
    lab[5:15, 5:15, 5:15] = 1          # tumour blob (1000 vox)
    lab[25:38, 25:38, 25:38] = 2       # bigger false blob (2197 vox)
    gt = lab == 1
    m = M.arm_masks(lab, [1])
    assert m["raw"].sum() == 1000 + 2197 and m["largest"].sum() == 2197 and m["jury"].sum() == 1000
    j = M.metrics(m["jury"], gt)
    assert j["dice"] == 1.0 and j["jaccard"] == 1.0 and j["hd95"] == 0.0
    r = M.metrics(m["raw"], gt)
    assert abs(r["jaccard"] - 1000 / 3197) < 1e-9 and r["hd95"] > 10           # far false blob -> large HD95
    l = M.metrics(m["largest"], gt)
    assert l["dice"] == 0.0
    e = M.metrics(np.zeros_like(gt), gt)
    assert e["empty"] == 1 and np.isnan(e["hd95"])


def test_summary_and_paired():
    import pandas as pd
    rows = []
    for i in range(30):
        for arm, d, h, e in (("raw", 0.6, 30.0, 0), ("largest", 0.5, 20.0, 0), ("jury", 0.8, 5.0, 0)):
            rows.append(dict(backbone="nnunet", split="val", cache_id=f"c{i}", arm=arm, dice=d, jaccard=d / (2 - d),
                             hd95=h if i else np.nan, nsd=0.5, empty=e if i else 1, pred_ml=1.0))
    df = pd.DataFrame(rows)
    sm = M.summarise(df)
    assert set(sm.arm) == set(M.ARMS) and sm.set_index("arm").loc["jury", "empty"] == 1
    cp = M.paired(df)
    r = cp[(cp.comparison == "jury vs raw") & (cp.metric == "hd95")].iloc[0]
    assert r.n == 29 and abs(r["diff"] + 25) < 1e-9

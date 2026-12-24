import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import s13c_benefit_model as C  # noqa: E402


def test_run(tmp_path):
    rng = np.random.default_rng(0)
    n = 400
    idx = pd.Index([f"p{i:03d}" for i in range(n)], name="cache_id")
    x1, x2 = rng.normal(size=n), rng.normal(size=n)
    fail = x1 > 0.85                                             # ~80 failures, queue 40
    fixable = fail & (x2 > -0.3)                                 # signal x2 says the click will fix it
    before = np.where(fail, 0.02, 0.8)
    after = np.where(fixable, 0.85, before)
    mech = np.where(fail & (x2 > -0.3), "jury-created", np.where(fail, "persistent", "other"))
    feats = pd.DataFrame(dict(x1=x1, x2=x2, outer_fold=np.arange(n) % 5, is_empty=0), index=idx)
    s13a = pd.DataFrame(dict(before=before, after=after, gain=after - before, mechanism=mech, route="blob",
                             outcome=np.where(after - before > 0.05, "beneficial", "neutral")), index=idx)
    s13a.loc["p000", ["after", "gain"]] = np.nan; s13a.loc["p000", "outcome"] = "unknown"
    rk = pd.DataFrame(dict(current=x1, D=x1, dual_max=x1), index=idx)      # risk ignores fixability
    out = tmp_path / "o"; out.mkdir()
    C.run(feats, s13a, rk, ["x1", "x2"], out)
    bt = pd.read_csv(out / "budgets.csv")
    b10 = bt[bt.budget == 0.10].set_index("arm")
    assert b10.loc["oracle max gain", "fail01"] <= b10.loc["benefit_lr", "fail01"] < b10.loc["D", "fail01"]
    assert b10.loc["mech_benefit", "fail01"] < b10.loc["D", "fail01"]
    v = json.loads((out / "verdict.json").read_text())
    assert v["verdict_C1"] in ("PASS", "FAIL") and v["oracle_check"]["queue"] == 40
    comp = pd.read_csv(out / "comparisons.csv")
    assert comp.dice_p_holm.notna().sum() == 5

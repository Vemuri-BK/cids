import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import s14a_field_flags as F  # noqa: E402


def test_end_to_end(tmp_path):
    rng = np.random.default_rng(0)
    n = 300
    ids = [f"p{i:03d}" for i in range(n)]
    e_d = rng.uniform(25, 45, n)
    s_d = e_d.copy(); s_d[:30] = 60.0                     # 30 category errors (T3 vs T2)
    n_d = e_d.copy(); n_d[:20] = e_d[:20]                 # nnU-Net right on 20 of them -> disagreement
    n_d[20:30] = 60.0                                     # both wrong on 10
    m, nm = [], []
    for i, c in enumerate(ids):
        m += [dict(split="train_oof", cache_id=c, mask="expert", diameter_mm=e_d[i], volume_ml=10.0, n_lesions=1),
              dict(split="train_oof", cache_id=c, mask="auto", diameter_mm=s_d[i], volume_ml=10.0, n_lesions=1)]
        nm.append(dict(hospital="nnunet_oof", cache_id=c, arm="transfer", diameter_mm=n_d[i], volume_ml=10.0, n_lesions=1))
    risk = rng.random(n); risk[20:30] += 5                # QC catches only the 10 'both wrong'
    pd.DataFrame(m).to_csv(tmp_path / "m.csv", index=False)
    pd.DataFrame(nm).to_csv(tmp_path / "n.csv", index=False)
    pd.DataFrame(dict(D=risk, current=risk), index=pd.Index(ids, name="cache_id")).to_csv(tmp_path / "rk.csv")
    out = tmp_path / "o"
    F.main(["--s5a", str(tmp_path / "m.csv"), "--s12e", str(tmp_path / "n.csv"), "--risks", str(tmp_path / "rk.csv"),
            "--out", str(out)])
    ff = pd.read_csv(out / "field_flags.csv")
    c10 = ff[(ff.field == "category") & (ff.rate == 0.10)].set_index("flag")
    assert c10.loc["qc (D)", "recall"] >= 10 / 30
    assert c10.loc["disagree", "recall"] >= 20 / 30
    assert c10.loc["combined (D + disagree)", "recall"] > c10.loc["qc (D)", "recall"] + 0.3
    v = json.loads((out / "verdict.json").read_text())
    assert v["verdict"] == "PASS"

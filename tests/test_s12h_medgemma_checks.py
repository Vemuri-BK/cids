import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import s12h_medgemma_checks as M  # noqa: E402
import s10a_doctor_assistant as S  # noqa: E402


def test_mcnemar():
    b, c, p = M.mcnemar_exact([1, 1, 1, 0], [0, 0, 1, 0])
    assert (b, c) == (2, 0) and abs(p - 0.5) < 1e-12
    assert M.mcnemar_exact([1, 0], [1, 0])[2] == 1.0


def test_end_to_end(tmp_path):
    held = pd.read_csv(ROOT / "configs" / "s10a_heldout_questions.csv")
    s10a = tmp_path / "s10a"; s10a.mkdir()
    tool = held.gold_tool.copy(); tool.iloc[0] = "out_of_scope"           # one MedGemma mistake
    p = np.full(len(held), 0.95); p[0] = 0.55
    pd.DataFrame(dict(intent=held.intent, question=held.question, gold_tool=held.gold_tool, tool=tool,
                      p_gold=p, p_chosen=p)).to_csv(s10a / "heldout_tools.csv", index=False)
    runs = [dict(question=q, tool=g, gold_tool=g, probs=json.dumps({g: 0.9})) for _, _, q, g in S.QUESTIONS]
    pd.DataFrame(runs).to_csv(s10a / "runs.csv", index=False)
    out = tmp_path / "o"
    M.main(["--s10a", str(s10a), "--out", str(out)])
    v = json.loads((out / "verdict.json").read_text())
    assert abs(v["medgemma_acc"] - 71 / 72) < 1e-9 and "decision" in v
    g = pd.read_csv(out / "gate.csv")
    r = g[(g.set == "held-out 72") & g.preregistered].iloc[0]
    assert r.mistakes == 1 and r.mistakes_flagged == 1 and r.correct_flagged == 0
    assert set(pd.read_csv(out / "classifier.csv").method) >= {"tfidf_lr", "tfidf_nn", "MedGemma"}

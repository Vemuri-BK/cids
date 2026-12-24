"""S12h (C7, CPU part): is a language model needed to choose the tool, and can its confidence gate mistakes?

Reads the saved S10a outputs only (MedGemma is not run here). Development data only; official test never read.
(1) Intent-classifier baselines: trained ONLY on the 24 fixed S10a questions (12 intents x 2 phrasings, the same
    information MedGemma's prompt had), tested on the 72 held-out wordings written after the scored run
    (configs/s10a_heldout_questions.csv), exactly as MedGemma's held-out test:
        tfidf_lr   word 1-2 + character 3-5 n-gram TF-IDF, logistic regression (C = 10)
        tfidf_nn   nearest training question by character n-gram cosine similarity
        embed_nn   nearest training question by sentence-embedding cosine (optional: --embed_model, skipped if the
                   model cannot be loaded; no download is attempted when HF_HUB_OFFLINE=1)
    MedGemma's held-out tool choice from S10a heldout_tools.csv. Paired exact McNemar test vs MedGemma.
    Pre-registered: 'language model needed for tool choice' only if MedGemma - best baseline >= 5 percentage points
    AND exact McNemar p < 0.05; otherwise a small classifier suffices.
(2) Confidence gate on MedGemma's tool probability p_chosen (pre-registered tau = 0.70: below it, ask the doctor to
    confirm the tool): coverage, accuracy above the gate, mistakes caught, on the 24 run questions (unique) and the
    72 held-out; accuracy by p_chosen band.
Outputs (<out>): classifier.csv, mcnemar.csv, gate.csv, verdict.json
Usage (server, cids env; CPU)
    python -u scripts/s12h_medgemma_checks.py [--embed_model sentence-transformers/all-MiniLM-L6-v2]
"""
from __future__ import annotations

import argparse
import json
import sys
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
TAU = 0.70
RULE = dict(needed="MedGemma - best baseline >= 0.05 on the 72 held-out wordings AND exact McNemar p < 0.05",
            gate=f"ask to confirm when p_chosen < {TAU}", train="the 24 fixed S10a questions only",
            note="pre-registered 24 Dec 2026 before any S12h metric")


def mcnemar_exact(a_ok, b_ok):
    a_ok, b_ok = np.asarray(a_ok, bool), np.asarray(b_ok, bool)
    b, c = int((a_ok & ~b_ok).sum()), int((~a_ok & b_ok).sum())
    n = b + c
    if n == 0:
        return b, c, 1.0
    k = min(b, c)
    p = 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n
    return b, c, float(min(p, 1.0))


def classifiers(train_q, train_y, test_q, embed_model=""):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import FeatureUnion
    out = {}
    fu = FeatureUnion([("w", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), lowercase=True)),
                       ("c", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), lowercase=True))])
    Xtr = fu.fit_transform(train_q); Xte = fu.transform(test_q)
    out["tfidf_lr"] = LogisticRegression(C=10.0, max_iter=5000).fit(Xtr, train_y).predict(Xte)
    ch = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), lowercase=True).fit(list(train_q) + list(test_q))
    sim = (ch.transform(test_q) @ ch.transform(train_q).T).toarray()
    out["tfidf_nn"] = np.asarray(train_y)[sim.argmax(1)]
    if embed_model:
        try:
            from sentence_transformers import SentenceTransformer
            m = SentenceTransformer(embed_model, device="cpu")
            e_tr = m.encode(list(train_q), normalize_embeddings=True)
            e_te = m.encode(list(test_q), normalize_embeddings=True)
            out["embed_nn"] = np.asarray(train_y)[(e_te @ e_tr.T).argmax(1)]
        except Exception as ex:                                   # model missing / offline: report and skip
            print(f"embed_nn skipped: {type(ex).__name__}: {str(ex)[:120]}")
    return out


def gate_table(df, name):
    rows = []
    for t in (0.5, 0.6, TAU, 0.8, 0.9, 0.95):
        hi = df.p_chosen >= t
        rows.append(dict(set=name, tau=t, n=len(df), coverage=float(hi.mean()),
                         acc_above=float(df.tool_ok[hi].mean()) if hi.any() else np.nan,
                         acc_all=float(df.tool_ok.mean()), mistakes=int((~df.tool_ok).sum()),
                         mistakes_flagged=int((~df.tool_ok & ~hi).sum()), correct_flagged=int((df.tool_ok & ~hi).sum()),
                         preregistered=bool(t == TAU)))
    return rows


def main(argv=None):
    import s10a_doctor_assistant as S
    ap = argparse.ArgumentParser()
    O = ROOT / "outputs"
    ap.add_argument("--s10a", default=str(O / "s10a_doctor_assistant"))
    ap.add_argument("--heldout", default=str(ROOT / "configs" / "s10a_heldout_questions.csv"))
    ap.add_argument("--embed_model", default="")
    ap.add_argument("--out", default=str(O / "s12h_medgemma_checks"))
    a = ap.parse_args(argv)
    out = Path(a.out).expanduser(); out.mkdir(parents=True, exist_ok=True)
    (out / "decision_rule.json").write_text(json.dumps(RULE, indent=1))
    s10a = Path(a.s10a).expanduser()

    tq = [q for _, _, q, _ in S.QUESTIONS]; ty = [g for _, _, _, g in S.QUESTIONS]
    held = pd.read_csv(a.heldout)
    mg = pd.read_csv(s10a / "heldout_tools.csv")
    mg = held[["question"]].merge(mg, on="question", how="left")
    if mg.tool.isna().any():
        raise SystemExit("S10a heldout_tools.csv does not cover every held-out wording")
    preds = classifiers(tq, ty, held.question.tolist(), a.embed_model)
    preds["MedGemma"] = mg.tool.to_numpy()
    rows, ok = [], {}
    for n, p in preds.items():
        ok[n] = np.asarray(p) == held.gold_tool.to_numpy()
        by = pd.Series(ok[n]).groupby(held.intent.to_numpy()).mean()
        rows.append(dict(method=n, accuracy=float(ok[n].mean()), min_intent=float(by.min()),
                         worst_intent=str(by.idxmin()), P1_rule=bool(ok[n].mean() >= 0.9 and by.min() >= 0.8)))
    cl = pd.DataFrame(rows)
    cl.to_csv(out / "classifier.csv", index=False)
    mc = []
    for n in preds:
        if n == "MedGemma":
            continue
        b, c, p = mcnemar_exact(ok["MedGemma"], ok[n])
        mc.append(dict(comparison=f"MedGemma vs {n}", medgemma_only_right=b, baseline_only_right=c,
                       diff=float(ok["MedGemma"].mean() - ok[n].mean()), p_exact=p))
    mc = pd.DataFrame(mc)
    mc.to_csv(out / "mcnemar.csv", index=False)
    best = cl[cl.method != "MedGemma"].sort_values("accuracy", ascending=False).iloc[0]
    bm = mc[mc.comparison == f"MedGemma vs {best.method}"].iloc[0]
    needed = bool(bm["diff"] >= 0.05 and bm.p_exact < 0.05)

    g = []
    mg["tool_ok"] = mg.tool == mg.gold_tool
    if "p_chosen" in mg:
        g += gate_table(mg[["p_chosen", "tool_ok"]], "held-out 72")
    rf = s10a / "runs.csv"
    if rf.exists():
        r = pd.read_csv(rf).drop_duplicates("question")
        r["p_chosen"] = [json.loads(p)[t] for p, t in zip(r.probs, r.tool)]
        r["tool_ok"] = r.tool == r.gold_tool
        g += gate_table(r[["p_chosen", "tool_ok"]], "run 24 (unique questions)")
    gt = pd.DataFrame(g)
    gt.to_csv(out / "gate.csv", index=False)
    ver = dict(best_baseline=best.method, best_baseline_acc=float(best.accuracy),
               medgemma_acc=float(cl[cl.method == "MedGemma"].accuracy.iloc[0]), diff=float(bm["diff"]),
               mcnemar_p=float(bm.p_exact), language_model_needed=needed,
               decision="MedGemma needed for tool choice" if needed else "a small classifier suffices for tool choice")
    (out / "verdict.json").write_text(json.dumps(ver, indent=1))
    pd.set_option("display.width", 200)
    print(f"S12h MedGemma checks (C7, CPU) | train 24 fixed questions | test {len(held)} held-out wordings\n")
    print(cl.round(4).to_string(index=False))
    print("\npaired exact McNemar:\n" + mc.round(4).to_string(index=False))
    print(f"\nconfidence gate (pre-registered tau {TAU}):\n" + gt.round(4).to_string(index=False))
    print("\nverdict:", json.dumps(ver, indent=1))
    print(f"-> {out}")


if __name__ == "__main__":
    main()

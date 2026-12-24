import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import s11a_failure_audit as A  # noqa: E402


def test_transition_counts():
    b = pd.Series([0.9, 0.05, 0.8, 0.0], index=list("abcd"))
    a = pd.Series([0.9, 0.7, 0.02, 0.0], index=list("abcd"))
    t = A.transition(b, a, 0.1)
    assert t == dict(stays_ok=1, rescued=1, harmed=1, stays_failed=1, before_failed=2, after_failed=2)


def test_classify_order():
    c = pd.DataFrame(dict(k=[1, 2], on_tumour=[1, 0]))
    none = pd.DataFrame(dict(k=[2], on_tumour=[0]))
    assert A.classify(0.0, c, {1}) == "missed_by_segmenter"
    assert A.classify(0.3, none, {2}) == "found_but_filtered"
    assert A.classify(0.3, c, {2}) == "dropped_by_jury"
    assert A.classify(0.3, c, {1}) == "kept_but_poor"


def test_qc_queue_empty_first():
    rv = pd.DataFrame(dict(cache_id=list("abcdefghij"), is_empty=[0, 0, 1] + [0] * 7,
                           risk_baseline=[0.9, 0.1, 0.0, 0.5, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8]))
    q, n = A.qc_queue(rv, 0.2)
    assert n == 2 and q == {"c", "a"}


def test_end_to_end(tmp_path):
    # p1 ok everywhere; p2 harmed (jury dropped the tumour blob); p3 rescued; p4 missed by the segmenter
    s8a = []
    for cid, raw, lar, jur in (("p1", .8, .8, .85), ("p2", .6, .6, .0), ("p3", .05, .7, .7), ("p4", .0, .0, .0)):
        for bb in ("segresnet", "nnunet"):
            for arm, d in (("raw", raw), ("largest", lar), ("jury", jur)):
                s8a.append(dict(backbone=bb, split="train_oof", cache_id=cid, arm=arm, dice=d))
    pd.DataFrame(s8a).to_csv(tmp_path / "s8a.csv", index=False)
    k3 = tmp_path / "s3k"; k3.mkdir()
    pd.DataFrame([
        dict(cache_id="p1", k=1, rank=0, size_vox=5000, inter_vox=4000, gt_vox=4500, on_tumour=1),
        dict(cache_id="p2", k=1, rank=0, size_vox=8000, inter_vox=3000, gt_vox=3500, on_tumour=1),
        dict(cache_id="p2", k=2, rank=1, size_vox=2000, inter_vox=0, gt_vox=3500, on_tumour=0),
        dict(cache_id="p3", k=1, rank=0, size_vox=3000, inter_vox=2500, gt_vox=2600, on_tumour=1),
        dict(cache_id="p4", k=1, rank=0, size_vox=1000, inter_vox=0, gt_vox=2000, on_tumour=0),
    ]).to_csv(k3 / "train_oof_table.csv", index=False)
    pd.DataFrame([dict(split="train_oof", cache_id=c, B0_rad_dice=d, B0_rad_subset=s) for c, d, s in
                  (("p1", .85, "1"), ("p2", .0, "2"), ("p3", .7, "1"), ("p4", .0, "1"))]).to_csv(
        k3 / "per_patient.csv", index=False)
    n3 = tmp_path / "s3n"; n3.mkdir()
    pd.DataFrame([dict(split="train_oof", cache_id=c, k=k, score=s, threshold=.5, kept=kp, outer_fold=0) for
                  c, k, s, kp in (("p1", 1, .9, True), ("p2", 1, .3, False), ("p2", 2, .6, True),
                                  ("p3", 1, .8, True), ("p4", 1, .55, True))]).to_csv(n3 / "jury_scores.csv",
                                                                                         index=False)
    pd.DataFrame(dict(cache_id=["p1", "p2", "p3", "p4"], is_empty=0, risk_baseline=[.1, .9, .2, .3])).to_csv(
        n3 / "train_oof_review.csv", index=False)
    pd.DataFrame(dict(cache_id=["p1", "p2", "p3", "p4"], collection=["DUKE", "ISPY2", "NACT", "DUKE"])).to_csv(
        tmp_path / "splits.csv", index=False)
    out = tmp_path / "out"
    A.main(["--s8a", str(tmp_path / "s8a.csv"), "--s3k", str(k3), "--s3n", str(n3),
            "--splits", str(tmp_path / "splits.csv"), "--budget", "0.25", "--out", str(out)])
    f = pd.read_csv(out / "failures.csv").set_index("cache_id")
    assert f.loc["p2", "state"] == "harmed" and f.loc["p2", "cause"] == "dropped_by_jury"
    assert abs(f.loc["p2", "tum_margin"] + 0.2) < 1e-9 and f.loc["p2", "in_qc_queue"] == 1
    assert f.loc["p3", "state"] == "rescued"
    assert f.loc["p4", "cause"] == "missed_by_segmenter"
    s = json.loads((out / "summary.json").read_text())
    assert s["causes"]["dropped_by_jury"] == 1 and s["qc_queue_size"] == 1
    t = pd.read_csv(out / "transitions.csv")
    r = t[(t.backbone == "segresnet") & (t.before == "raw") & (t.threshold == 0.1)].iloc[0]
    assert r.harmed == 1 and r.rescued == 1 and r.stays_failed == 1

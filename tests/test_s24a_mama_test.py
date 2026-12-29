import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import s24a_mama_test as T  # noqa: E402


# ------------------------------------------------------------------------------------------ pure functions
def test_review_size_order_and_ties():
    r = np.array([0.2, np.inf, 0.9, 0.9, 0.1])
    cid = np.array(["e", "d", "c", "b", "a"])
    sel = T.review(r, cid, 0.6)                      # round(3.0) = 3: inf first, then the tie b < c
    assert sel.tolist() == [False, True, True, True, False]
    assert T.review(r, cid, 0.0).sum() == 0 and T.review(r, cid, 1.0).all()


def test_options_and_choose():
    c = pd.DataFrame(dict(k=[1, 2, 3], inter_vox=[0, 80, 10], size_vox=[50, 100, 40], score=[0.9, 0.3, 0.6],
                          kept=[True, False, False]))
    d, ks = T.options(c, G=100)
    assert d["A"] == 0.0 and ks["A"] == [1]
    assert ks["B"] == [3] and ks["C"] == [2]             # B = best-scoring rejected blob
    assert d["C"] == pytest.approx(0.8)
    assert T.choose(d) == "C"
    assert T.choose({"A": 0.4, "B": 0.3}) == T.NONE
    assert T.choose({"A": 0.7, "B": 0.7}) == "A"          # tie -> A


def test_after_help_choose_vs_click():
    before = np.array([0.0, 0.8, 0.05])
    opt = [{"A": 0.0, "B": 0.9}, {"A": 0.8}, {"A": 0.05}]
    click_d = np.array([0.7, 0.85, 0.6])
    src_c = np.array(["Cn", "Cn", "nni"])
    sel = np.array([True, False, True])
    d, src, ck = T.after_help(before, opt, click_d, src_c, sel, True)
    assert d.tolist() == [0.9, 0.8, 0.6] and src.tolist() == ["B", "A", "nni"] and ck.tolist() == [False, False, True]
    d, src, ck = T.after_help(before, opt, click_d, src_c, sel, False)
    assert d.tolist() == [0.7, 0.8, 0.6] and ck.sum() == 2
    row = T.summary_row("x", before, d, sel, ck)
    assert row["fail01"] == 0 and row["queued"] == 2 and row["resolved_by_choice"] == 0.0


def test_bootstraps_holm_mcnemar():
    x, y = np.full(50, 0.8), np.full(50, 0.7)
    dd = T.boot_mean_diff(x, y, 200, 0)
    assert dd[0] == pytest.approx(0.1) and dd[1] > 0 and dd[3] == pytest.approx(1 / 200)
    after, before = np.zeros(50, int), np.zeros(50, int)
    before[:10] = 1; after[:2] = 1
    c = T.boot_count_diff(after, before, 500, 0)
    assert c[0] == -8 and c[2] < 0
    m = T.mcnemar_exact(after.astype(bool), before.astype(bool))
    assert m["rescued"] == 8 and m["new"] == 0 and m["p"] < 0.01
    h = T.holm(dict(E1=0.01, E2=0.04))
    assert h == dict(E1=0.02, E2=0.04)
    h = T.holm(dict(E1=0.03, E2=0.02))
    assert h["E2"] == 0.04 and h["E1"] == 0.04            # monotone


def test_answers_and_error_types():
    e = pd.DataFrame(dict(diameter_mm=[15, 30, 60, 40], t_stage=["T1", "T2", "T3", "T2"], volume_ml=[1, 5, 20, 8]))
    a = pd.DataFrame(dict(diameter_mm=[16, 30, 45, 0], t_stage=["T1", "T2", "T2", "T0"], volume_ml=[1.1, 5, 12, 0]))
    r = T.answer_block("m", a, e)
    assert r["category_correct"] == 0.5 and r["size_within_5mm"] == 0.5 and r["under_staged"] == 2
    assert r["acc_T2"] == 0.5 and r["n_T3"] == 1
    et = T.error_types("m", [0.8, 0.7, 0.6, 0.0], a, e)
    assert et == dict(mask="m", missed_empty=1, wrong_lesion=0, under_staged=1, over_staged=0,
                      size_error_gt5mm_same_category=0, correct=2)


def test_parity_checks_raise_on_mismatch():
    cid = np.array(["a", "b"])
    res = pd.DataFrame(dict(ind_A_dice=[0.5, 0.6], rel_A_dice=[0.5, 0.6], keep_all_dice=[0.4, 0.6], Cn_dice=[0.9, 0.1],
                            ind_B_dice=[0.2, np.nan], ind_C_dice=[np.nan, np.nan], rel_B_dice=[0.2, np.nan],
                            rel_C_dice=[np.nan, np.nan], nni_dice=[np.nan, 0.3]), index=cid)
    oc = pd.DataFrame(dict(Cn_dice=[0.9, 0.1]), index=cid)
    ref = pd.DataFrame(dict(B0_rad_dice=[0.5, 0.6]), index=cid)
    opts = {j: [({"A": 0.5, "B": 0.2}, {}), ({"A": 0.6}, {})] for j in ("ind", "rel")}
    nn = pd.DataFrame(dict(dice=[0.3]), index=["b"])
    T.parity_checks(res, cid, np.array([0.5, 0.6]), np.array([0.5, 0.6]), np.array([0.4, 0.6]), oc, ref, opts, nn, {"b"})
    with pytest.raises(SystemExit):
        T.parity_checks(res, cid, np.array([0.5, 0.61]), np.array([0.5, 0.6]), np.array([0.4, 0.6]), oc, ref, opts, nn,
                        {"b"})
    nn2 = pd.DataFrame(dict(dice=[0.35]), index=["b"])
    with pytest.raises(SystemExit):
        T.parity_checks(res, cid, np.array([0.5, 0.6]), np.array([0.5, 0.6]), np.array([0.4, 0.6]), oc, ref, opts, nn2,
                        {"b"})


# ------------------------------------------------------------------------------------------ end-to-end on fake data
class FakeArm:
    """Stands in for the frozen B0_rad arm: score = SegResNet mean probability of the candidate."""
    def scores(self, model, p):
        return p["feats"]["seg_prob_mean"].to_numpy(float)


def _dice(m, g):
    s = int(m.sum()) + int(g.sum())
    return 0.0 if s == 0 else 2.0 * int((m & g).sum()) / s


def _world(tmp, n=24, seed=0):
    """Fake cache, component maps, candidate table, S3o / S3t / S22A outputs and an S24A freeze."""
    import torch
    import s19a_set_jury as Z
    import s22a_relational_pipeline as R
    import s3j_selection_tradeoff as J
    import s3i_subset_jury as S
    from s11e_qc_rejection import BASE, NEW
    from sklearn.linear_model import LogisticRegression
    rng = np.random.default_rng(seed)
    O = tmp / "outputs"
    for d in ("s3o_final/frozen", "s3o_final/test", "s22a_relational_pipeline/frozen", "s3t_test", "s5a_answers",
              "s3f_jury_masks/s3f_jury/cases"):
        (O / d).mkdir(parents=True, exist_ok=True)
    (tmp / "cache" / "train").mkdir(parents=True); (tmp / "cache" / "val").mkdir(parents=True)
    (O / "s5a_answers" / "geometry.json").write_text(json.dumps(dict(lr_axis=0)))
    sh = (16, 16, 16)
    rows, s3t, ids = [], [], []
    for i in range(n):
        cid = f"{['duke', 'ispy2'][i % 2]}_{i:03d}"; ids.append(cid)
        gt = np.zeros(sh, bool); gt[2:7, 2:7, 2:7] = True
        lab = np.zeros(sh, np.int32)
        K = [0, 1, 2, 3][i % 4]
        if K >= 1:
            if i % 3 == 0:
                lab[3:8, 3:8, 3:8] = 1                  # on the tumour
            else:
                lab[10:13, 10:13, 10:13] = 1            # a false blob, far from the tumour
        if K >= 2:
            lab[3:7, 2:7, 2:6] = 2 if i % 3 else lab[3:7, 2:7, 2:6]
        if K >= 3:
            lab[12:15, 1:4, 1:4] = 3
        img = rng.uniform(size=(2,) + sh).astype(np.float16)
        np.savez(tmp / "cache" / "val" / f"{cid}.npz", image=img, label=gt.astype(np.uint8))
        np.savez(O / "s3f_jury_masks/s3f_jury/cases" / f"{cid}.npz", lab=lab, seg=np.zeros(sh, np.uint8))
        ks = [k for k in np.unique(lab) if k > 0]
        sizes = {k: int((lab == k).sum()) for k in ks}
        order = sorted(ks, key=lambda k: (-sizes[k], k))
        for r_, k in enumerate(order):
            pm = float(rng.uniform(0.3, 0.95))
            rows.append(dict(cache_id=cid, k=int(k), rank=float(r_), n_cand=float(len(ks)), size_vox=sizes[k],
                             inter_vox=int(((lab == k) & gt).sum()), gt_vox=int(gt.sum()), log_seg_ml=np.log(sizes[k] / 1000),
                             seg_prob_mean=pm, seg_prob_max=min(1.0, pm + 0.05)))
        if not ks:
            rows.append(dict(cache_id=cid, k=-1, rank=np.nan, n_cand=0.0, size_vox=0, inter_vox=0, gt_vox=int(gt.sum()),
                             log_seg_ml=np.nan, seg_prob_mean=np.nan, seg_prob_max=np.nan))
        p = (4, 4, 4)
        if ks:
            idx = np.argwhere(lab > 0)
            dd = np.sqrt(((idx - np.array(p)) ** 2).sum(1)); j = int(np.argmin(dd))
            ck, dist = int(lab[tuple(idx[j])]), float(dd[j])
            cdice = _dice(lab == ck, gt)
        else:
            ck, dist, cdice = 0, np.nan, 0.0
        s3t.append(dict(split="test", cache_id=cid, click="deep", click_xyz=json.dumps(list(p)), cn_k=ck,
                        cn_dist_mm=dist, Cn_dice=cdice))
        s3t.append(dict(split="test", cache_id=cid, click="offset", click_xyz=json.dumps(list(p)), cn_k=ck,
                        cn_dist_mm=dist, Cn_dice=cdice))
    tab = pd.DataFrame(rows)
    tab.to_csv(O / "s3o_final/test/test_table.csv", index=False)
    pd.DataFrame(s3t).to_csv(O / "s3t_test/outcomes.csv", index=False)
    pd.DataFrame(dict(patient_id=[c.upper() for c in ids], official="test", split="test", cache_id=ids,
                      collection=[c.split("_")[0].upper() for c in ids])).to_csv(tmp / "splits.csv", index=False)
    C = json.loads((ROOT / "configs" / "s3i_subset_jury.json").read_text())
    feats = ["seg_prob_mean", "rank"]
    fr = dict(arm=FakeArm(), model=None, threshold=0.6, features=feats)
    (O / "s3o_final/frozen/b0_rad.pkl").write_bytes(pickle.dumps(fr))
    pats = J.load_patients(O / "s3o_final/test/test_table.csv", feats, C["forbidden_features"])
    pp = []
    for p_ in pats:
        m = J.decide_threshold(fr["arm"], None, p_, 0.6)
        pp.append(dict(cache_id=p_["cid"], B0_rad_dice=S.dice_counts(p_["tgt"], m), B0_rad_subset=S.mask_str(p_, m)))
    pd.DataFrame(pp).to_csv(O / "s3o_final/test/per_patient.csv", index=False)
    # Relational Jury: a tiny set transformer trained on the fake candidates (real S22A save format)
    torch.set_num_threads(1)
    old = dict(Z.HP); Z.HP["epochs"] = 2
    try:
        cols = ["seg_prob_mean", "rank", "log_seg_ml"]
        tr = J.load_patients(O / "s3o_final/test/test_table.csv", cols, C["forbidden_features"])
        for p_ in tr:
            p_["tgt"]["I"] = p_["tgt"]["I"]
        ms = [R.fit_net(tr, cols, 3)]
    finally:
        Z.HP.clear(); Z.HP.update(old)
    torch.save(dict(states=[m[0].state_dict() for m in ms], mu=[m[1] for m in ms], sd=[m[2] for m in ms],
                    threshold=0.5, cols=cols), O / "s22a_relational_pipeline/frozen/relational_jury.pt")
    X = rng.normal(size=(60, len(BASE + NEW))); y = (rng.uniform(size=60) > 0.7).astype(int)
    for name, cc in (("self_check.pkl", BASE + NEW), ("basic_self_check.pkl", BASE)):
        m = LogisticRegression().fit(X[:, :len(cc)], y)
        (O / "s22a_relational_pipeline/frozen" / name).write_bytes(pickle.dumps(dict(model=m, cols=cc)))
    out = tmp / "s24a"; (out / "frozen").mkdir(parents=True)
    for name, cc in (("indep_self_check.pkl", BASE + NEW), ("indep_basic_self_check.pkl", BASE)):
        m = LogisticRegression().fit(X[:, :len(cc)], y)
        (out / "frozen" / name).write_bytes(pickle.dumps(dict(model=m, cols=cc)))
    # nnInteractive outcomes for clicks > 5 mm from every blob (as the nni step writes them)
    oc = pd.DataFrame(s3t); oc = oc[oc.click == "deep"].set_index("cache_id")
    (out / "nni_masks").mkdir()
    nrows = []
    for cid in oc.index[oc.cn_dist_mm.fillna(np.inf) > 5]:
        gt = np.load(tmp / "cache" / "val" / f"{cid}.npz")["label"] > 0
        mk = np.zeros(sh, bool); mk[2:6, 2:7, 2:7] = True
        np.savez_compressed(out / "nni_masks" / f"{cid}.npz", mask=mk.astype(np.uint8))
        nrows.append(dict(cache_id=cid, dice=_dice(mk, gt), seconds=0.1, click_xyz="[4, 4, 4]"))
    pd.DataFrame(nrows).to_csv(out / "nni_clicks.csv", index=False)
    P = dict(b0_rad=O / "s3o_final/frozen/b0_rad.pkl", test_table=O / "s3o_final/test/test_table.csv",
             s3o_pp=O / "s3o_final/test/per_patient.csv", s3t=O / "s3t_test/outcomes.csv")
    P.update({n: O / "s22a_relational_pipeline/frozen" / n for n in ("relational_jury.pt", "self_check.pkl",
                                                                    "basic_self_check.pkl")})
    man = {"inputs": {k: dict(path=str(v), md5=T.md5(v)) for k, v in P.items()}}
    for n_ in ("indep_self_check.pkl", "indep_basic_self_check.pkl"):
        man[n_] = dict(md5=T.md5(out / "frozen" / n_))
    (out / "frozen" / "manifest.json").write_text(json.dumps(man))
    (out / "test_plan.json").write_text(json.dumps(T.PLAN))
    args = ["--step", "test", "--outputs", str(O), "--cache_root", str(tmp / "cache"), "--splits", str(tmp / "splits.csv"),
            "--expect_n", str(n), "--workers", "2", "--threads", "1", "--out", str(out)]
    return out, args, n


def test_end_to_end_once(tmp_path):
    out, args, n = _world(tmp_path)
    T.main(args)
    for f in ("per_patient.csv", "mask_metrics.csv", "pipelines.csv", "automatic_summary.csv", "comparisons.csv",
              "self_check_capture.csv", "answers.csv", "error_types.csv", "triage_curve.csv", "endpoints.json",
              "runtime.json", "done.json"):
        assert (out / f).exists(), f
    e = json.loads((out / "endpoints.json").read_text())
    per = pd.read_csv(out / "per_patient.csv")
    assert len(per) == n
    assert e["E1"]["diff"] == pytest.approx((per.relational - per.raw).mean())
    assert e["E2"]["before"] == int((per.independent < 0.1).sum()) and e["E2"]["after"] == int((per.assisted_primary < 0.1).sum())
    assert e["E2"]["queued"] == int(round(0.10 * n)) == int(per.queued_primary.sum())
    # outside the queue the assisted mask is the Independent Jury mask
    q = per.queued_primary.astype(bool)
    assert np.allclose(per.assisted_primary[~q], per.independent[~q])
    pipe = pd.read_csv(out / "pipelines.csv")
    full = pipe[(pipe.jury == "ind") & (pipe.check == "self_check") & (pipe.budget == 1.0) & (pipe.arm == "Click only")]
    assert int(full.queued.iloc[0]) == n
    with pytest.raises(SystemExit):                       # evaluated once
        T.main(args)


def test_refuses_changed_input(tmp_path):
    out, args, n = _world(tmp_path)
    t = tmp_path / "outputs" / "s3o_final/test/test_table.csv"
    t.write_text(t.read_text() + "\n")
    with pytest.raises(SystemExit):
        T.main(args)
    assert not (out / "done.json").exists()


def test_refuses_without_nni(tmp_path):
    out, args, n = _world(tmp_path)
    (out / "nni_clicks.csv").unlink()
    with pytest.raises(SystemExit):
        T.main(args)

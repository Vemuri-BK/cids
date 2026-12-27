"""S22A (CONFIRMATION, development data): the final pipeline with the Relational Jury as the main jury.

Names (docs: claude/cids_glossary.md): Finder = SegResNet; Relational Jury = S19A set transformer; Tree Jury = B0_rad;
Self-Check = Model D (13 signals incl. rejected blobs, target Dice < 0.1); Basic Self-Check = 7 signals, target < 0.5;
Click step = 5 mm rule (Finder blob within 5 mm, else the saved Click-tool mask); Choose step = blob prompt (S15E).
The design is FIXED before this run (external plan v3); this script only measures it. Whatever the result, the
Relational Jury stays the main jury (no switching back).
Steps
  --step oof      Relational Jury out-of-fold on the 1,080 Finder patients, exactly as S19A (seeds, folds, threshold,
                  8 threads), saving EVERY candidate's score / threshold / kept. Parity: per-patient Dice = S19A (stop
                  if not exact).
  --step freeze   frozen models for validation / external use, md5 manifest:
                    relational_jury.pt         trained on all 1,080 Finder patients (S19A val recipe; parity: val Dice
                                               = S19A val per patient)
                    pooled_relational_jury.pt  trained on all 4 segmenters' out-of-fold candidates (J1 recipe, inner
                                               folds by patient)
                    self_check.pkl / basic_self_check.pkl   fitted on all 1,080 Relational-Jury out-of-fold signals
  --step analyse  Self-Check and Basic Self-Check re-fitted out-of-fold on the Relational Jury's signals; review queues
                  5 / 10 / 20%; Click step and Choose step on each queue (click outcomes are jury-independent: S13E-filled
                  S13A/B 'after'); compared with the Tree Jury numbers (S13B / S15E).
Outputs (<out>): candidate_scores.csv, per_patient_oof.csv, frozen/ (+ manifest.json), signals.csv, risks.csv,
                 pipeline.csv, verdict.json
Usage (server, cids env):
  python -u scripts/s22a_relational_pipeline.py --step oof --threads 8
  python -u scripts/s22a_relational_pipeline.py --step freeze --threads 8
  python -u scripts/s22a_relational_pipeline.py --step analyse
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import s19a_set_jury as Z  # noqa: E402

BUDGETS = [0.05, 0.10, 0.20]


# ------------------------------------------------------------------------------------------ nets (= Z.fit_predict)
def fit_net(train, cols, seed):
    """Identical to s19a fit_predict up to the trained network; returns (net, mu, sd)."""
    import torch
    torch.manual_seed(seed); np.random.seed(seed)
    tr = [p for p in train if p["K"] > 0]
    mu, sd = Z.standardiser(tr, cols)
    X, Y, P = map(torch.from_numpy, Z.to_batch(tr, cols, mu, sd))
    net = Z.make_net(len(cols), True)
    opt = torch.optim.AdamW(net.parameters(), lr=Z.HP["lr"], weight_decay=Z.HP["wd"])
    lossf = torch.nn.BCEWithLogitsLoss(reduction="none")
    g = torch.Generator().manual_seed(seed)
    for _ in range(Z.HP["epochs"]):
        net.train()
        for idx in torch.randperm(len(tr), generator=g).split(Z.HP["batch"]):
            out = net(X[idx], P[idx])
            l = (lossf(out, Y[idx]) * (~P[idx])).sum() / (~P[idx]).sum()
            opt.zero_grad(); l.backward(); opt.step()
    net.eval()
    return net, mu, sd


def predict(models, pats, cols):
    """models: list of (net, mu, sd); mean probability per candidate, as Z.ensemble."""
    import torch
    te = [p for p in pats if p["K"] > 0]
    runs = []
    for net, mu, sd in models:
        Xt, _, Pt = map(torch.from_numpy, Z.to_batch(te, cols, mu, sd))
        with torch.no_grad():
            pr = torch.sigmoid(net(Xt, Pt)).numpy()
        runs.append({p["cid"]: pr[i, :p["K"]] for i, p in enumerate(te)})
    return {c: np.mean([r[c] for r in runs], 0) for c in runs[0]} if runs else {}


def md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


# ------------------------------------------------------------------------------------------ common loading
def load(a):
    import s3j_selection_tradeoff as J
    import s5l_feature_groups as L
    C = json.loads(Path(a.config).expanduser().read_text())
    _, FB, _ = L.arms_features(C)
    s3k = Path(a.s3k).expanduser()
    train = J.load_patients(s3k / "train_oof_table.csv", FB, C["forbidden_features"])
    val = J.load_patients(s3k / "val_table.csv", FB, C["forbidden_features"])
    folds = dict(pd.read_csv(s3k / "folds.csv")[["cache_id", "outer_fold"]].values)
    return C, FB, train, val, folds


def s19a_ref(a, split):
    s = pd.read_csv(Path(a.s19a).expanduser() / "per_patient.csv")
    return s[s.split == split].set_index("cache_id").ST


# ------------------------------------------------------------------------------------------ steps
def step_oof(a, out):
    import s3i_subset_jury as S
    C, FB, train, _, folds = load(a)
    rows, dice, t0 = [], {}, time.time()
    for f in range(C["outer_folds"]):
        seed = C["seed"] + 101 * (f + 1)
        tr = [p for p in train if folds[p["cid"]] != f]
        te = [p for p in train if folds[p["cid"]] == f]
        t = Z.choose_threshold(tr, FB, True, seed, C, S)
        sc = Z.ensemble(tr, te, FB, True, seed)
        for p in te:
            keep = Z.decide(p, sc.get(p["cid"]), t, S.keep_threshold)
            dice[p["cid"]] = S.dice_counts(p["tgt"], keep)
            for k, s_, kp in zip(p["k"], sc.get(p["cid"], np.zeros(0)), keep):
                rows.append(dict(cache_id=p["cid"], k=int(k), score=float(s_), threshold=float(t), kept=bool(kp),
                                 outer_fold=f))
        print(f"  outer fold {f}: threshold {t} | {(time.time() - t0) / 60:.1f} min", flush=True)
    ref = s19a_ref(a, "train_oof")
    d = pd.Series(dice)
    diff = (d - ref.reindex(d.index)).abs()
    print(f"parity with S19A (train out-of-fold): {int((diff > 1e-9).sum())} of {len(d)} patients differ", flush=True)
    if (diff > 1e-9).any():
        raise SystemExit("PARITY FAILED: use the same thread count as S19A (8) and the same environment")
    pd.DataFrame(rows).to_csv(out / "candidate_scores.csv", index=False)
    d.rename("dice").rename_axis("cache_id").to_csv(out / "per_patient_oof.csv")
    print(f"PARITY OK -> {out / 'candidate_scores.csv'}")


def step_freeze(a, out):
    import torch
    import s3i_subset_jury as S
    import s21a_pooled_jury as P21
    C, FB, train, val, folds = load(a)
    fz = out / "frozen"; fz.mkdir(exist_ok=True)
    man = {}
    # 1) Relational Jury on all 1,080 Finder patients (S19A validation recipe)
    t = Z.choose_threshold(train, FB, True, C["seed"], C, S)
    models = [fit_net(train, FB, C["seed"] + 17 * s) for s in range(Z.HP["seeds"])]
    sc = predict(models, val, FB)
    vd = pd.Series({p["cid"]: S.dice_counts(p["tgt"], Z.decide(p, sc.get(p["cid"]), t, S.keep_threshold)) for p in val})
    diff = (vd - s19a_ref(a, "val").reindex(vd.index)).abs()
    print(f"Relational Jury frozen: threshold {t}; validation mean Dice {vd.mean():.4f}; parity with S19A val: "
          f"{int((diff > 1e-9).sum())} of {len(vd)} differ", flush=True)
    if (diff > 1e-9).any():
        raise SystemExit("PARITY FAILED (validation): frozen model does not reproduce S19A")
    f1 = fz / "relational_jury.pt"
    torch.save(dict(states=[m[0].state_dict() for m in models], mu=[m[1] for m in models], sd=[m[2] for m in models],
                    threshold=t, cols=FB, hp=Z.HP, seeds=[C["seed"] + 17 * s for s in range(Z.HP["seeds"])],
                    threads=torch.get_num_threads(), trained_on="SegResNet out-of-fold, 1,080 training patients"), f1)
    man["relational_jury.pt"] = dict(md5=md5(f1), threshold=t, val_mean_dice=float(vd.mean()))
    # 2) Pooled Relational Jury (all 4 segmenters, inner folds by patient as J1)
    P21.load(dict(config=a.config, s3k=a.s3k, nnunet=a.nnunet, resenc=a.resenc, swin=a.swin, folds=a.folds))
    pool = [p for s in P21.SEGS for p in P21.D["pats"][s]]
    tp = Z.choose_threshold(pool, FB, True, C["seed"], C, S)
    pm = [fit_net(pool, FB, C["seed"] + 17 * s) for s in range(Z.HP["seeds"])]
    f2 = fz / "pooled_relational_jury.pt"
    torch.save(dict(states=[m[0].state_dict() for m in pm], mu=[m[1] for m in pm], sd=[m[2] for m in pm],
                    threshold=tp, cols=FB, hp=Z.HP, seeds=[C["seed"] + 17 * s for s in range(Z.HP["seeds"])],
                    threads=torch.get_num_threads(), trained_on="out-of-fold candidates of SegResNet, nnU-Net, "
                    "ResEnc-M, SwinUNETR (1,080 patients each)"), f2)
    man["pooled_relational_jury.pt"] = dict(md5=md5(f2), threshold=tp)
    print(f"Pooled Relational Jury frozen: threshold {tp}", flush=True)
    # 3) Self-Check / Basic Self-Check on all 1,080 Relational-Jury out-of-fold signals
    sig = signals(a, out)
    import s18a_qc_transfer as Q
    from s11e_qc_rejection import BASE, NEW
    ne = sig[sig.is_empty == 0]
    for name, cols, target in (("self_check", BASE + NEW, "fail01"), ("basic_self_check", BASE, "fail05")):
        m = Q.lr().fit(ne[cols].to_numpy(float), ne[target].to_numpy())
        fp = fz / f"{name}.pkl"
        with open(fp, "wb") as fh:
            pickle.dump(dict(model=m, cols=cols, target=target, empty_first=True), fh)
        man[f"{name}.pkl"] = dict(md5=md5(fp), cols=cols, target=target)
    man["note"] = "frozen 28 Dec 2026 before any external prediction; deterministic with the same thread count"
    (fz / "manifest.json").write_text(json.dumps(man, indent=1))
    print(json.dumps(man, indent=1))


def signals(a, out):
    import s18a_qc_transfer as Q
    tab = pd.read_csv(Path(a.s3k).expanduser() / "train_oof_table.csv")
    sc = pd.read_csv(out / "candidate_scores.csv")
    cand = tab[tab.k >= 0][["cache_id", "k", "rank", "size_vox", "seg_prob_mean", "seg_prob_max"]].merge(
        sc, on=["cache_id", "k"], how="inner", validate="one_to_one")
    pm = pd.read_csv(a.s8a)
    pm = pm[(pm.backbone == "segresnet") & (pm.split == "train_oof")].pivot(index="cache_id", columns="arm", values="dice")
    d = pd.read_csv(out / "per_patient_oof.csv").set_index("cache_id").dice
    pp = pd.DataFrame(dict(cache_id=d.index, raw_dice=pm.raw.reindex(d.index).to_numpy(), dice=d.to_numpy()))
    folds = dict(pd.read_csv(Path(a.folds).expanduser())[["cache_id", "outer_fold"]].values)
    sig = Q.signals_table(cand, pp, folds)
    sig.to_csv(out / "signals.csv")
    return sig


def step_analyse(a, out):
    import s15e_blob_prompt as B
    import s18a_qc_transfer as Q
    from s11e_qc_rejection import BASE, NEW, review
    sig = signals(a, out)
    R = dict(self_check=Q.cross_risk(sig, sig, BASE + NEW, "fail01"),
             basic_self_check=Q.cross_risk(sig, sig, BASE, "fail05"))
    pd.DataFrame(R, index=sig.index).to_csv(out / "risks.csv")
    click = pd.read_csv(a.click, index_col=0)                          # S13E-filled: 'after' = one-click outcome
    pp = pd.DataFrame(dict(before=sig.dice, after=click.after.reindex(sig.index)), index=sig.index)
    if pp.after.isna().any():
        raise SystemExit(f"{int(pp.after.isna().sum())} patients lack a click outcome")
    # Choose-step options from the Relational Jury's kept / rejected blobs
    tab = pd.read_csv(Path(a.s3k).expanduser() / "train_oof_table.csv")
    G = tab.groupby("cache_id").gt_vox.first()
    cand = tab[tab.k >= 0][["cache_id", "k", "inter_vox", "size_vox"]].merge(
        pd.read_csv(out / "candidate_scores.csv")[["cache_id", "k", "score", "kept"]], on=["cache_id", "k"], how="left")
    cand["kept"] = cand.kept.fillna(False).astype(bool); cand["score"] = cand.score.fillna(-1.0)
    by = dict(tuple(cand.groupby("cache_id")))
    opts = [B.options(by[c], G[c], 3) if c in by else {"A": 0.0} for c in sig.index]
    worst = max(abs(o["A"] - b) for o, b in zip(opts, pp.before))
    if worst > 1e-6:
        raise SystemExit(f"PARITY FAILED: option A != Relational Jury Dice (max {worst:.2e})")
    cid = sig.index.to_numpy()
    rows = [B.summarise("no help", pp, np.zeros(len(pp), bool), pp.before.to_numpy(float), np.zeros(len(pp), bool))]
    rows[0]["budget"] = 0.0
    for b in BUDGETS:
        for qn, r in list(R.items()) + [("oracle (lowest Dice)", -pp.before.to_numpy(float))]:
            sel = review(r, cid, b)
            d, ck = B.final_dice(pp, sel, [B.NONE if s else None for s in sel], opts)
            rows.append(dict(budget=b, **B.summarise(f"{qn} + Click step", pp, sel, d, ck)))
            if qn != "oracle (lowest Dice)":
                picks = [B.choose(o, 0.5) if s else None for o, s in zip(opts, sel)]
                d, ck = B.final_dice(pp, sel, picks, opts)
                rows.append(dict(budget=b, **B.summarise(f"{qn} + Choose step, else Click", pp, sel, d, ck)))
        n = int(round(b * len(pp)))
        rows.append(dict(budget=b, arm="random (expected) + Click step", queued=n,
                         mean_dice=float(pp.before.mean() + (pp.after - pp.before).mean() * n / len(pp))))
    t = pd.DataFrame(rows)
    t.to_csv(out / "pipeline.csv", index=False)
    caught = {q: {b: int((review(r, cid, b) & (sig.fail01.to_numpy() == 1)).sum()) for b in BUDGETS} for q, r in R.items()}
    ref_tree = dict(no_help=dict(mean_dice=0.7532, fail01=60), self_check_click=dict(mean_dice=0.7774, fail01=21),
                    basic_click=dict(mean_dice=0.7740, fail01=32),
                    self_check_choose=dict(mean_dice=0.7769, fail01=21, clicks=43, resolved=0.602))
    v = dict(note="descriptive confirmation; design fixed before this run (external plan v3)",
             relational=dict(fail01_no_help=int((pp.before < 0.1).sum()), caught_by_self_check=caught["self_check"],
                             caught_by_basic=caught["basic_self_check"],
                             auroc_self_check=Q.auroc(sig.fail01, R["self_check"]),
                             auroc_basic=Q.auroc(sig.fail01, R["basic_self_check"])),
             tree_jury_reference=ref_tree)
    (out / "verdict.json").write_text(json.dumps(v, indent=1, default=str))
    pd.set_option("display.width", 220)
    print(f"Relational Jury pipeline | {len(pp)} Finder patients | complete misses before help: "
          f"{int((pp.before < 0.1).sum())} (jury-created {int(sig.jury_created.sum())}, persistent {int(sig.persistent.sum())})\n")
    print(t.round(4).to_string(index=False))
    print("\n" + json.dumps(v, indent=1, default=str))
    print(f"-> {out}")


def main(argv=None):
    import torch
    ap = argparse.ArgumentParser()
    O = ROOT / "outputs"
    ap.add_argument("--step", choices=["oof", "freeze", "analyse"], required=True)
    ap.add_argument("--s3k", default=str(O / "s3k_radiomics"))
    ap.add_argument("--s19a", default=str(O / "s19a_set_jury"))
    ap.add_argument("--s8a", default=str(O / "s8a_mask_metrics" / "per_patient.csv"))
    ap.add_argument("--click", default=str(O / "s13e_missing_nni" / "s13ab_filled" / "per_patient.csv"))
    ap.add_argument("--nnunet", default=str(O / "s6k_nnunet_oof_jury"))
    ap.add_argument("--resenc", default=str(O / "s6k_resenc_oof_jury"))
    ap.add_argument("--swin", default=str(O / "s20a_swin_oof_jury"))
    ap.add_argument("--folds", default=str(O / "s3k_radiomics" / "folds.csv"))
    ap.add_argument("--config", default=str(ROOT / "configs" / "s3i_subset_jury.json"))
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out", default=str(O / "s22a_relational_pipeline"))
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads)
    out = Path(a.out).expanduser(); out.mkdir(parents=True, exist_ok=True)
    dict(oof=step_oof, freeze=step_freeze, analyse=step_analyse)[a.step](a, out)


if __name__ == "__main__":
    main()

"""S19A (PRE-REGISTERED, development data): a relational jury - candidates judged TOGETHER by a small set transformer.

The radiomics jury (B0_rad, gradient boosting) scores each candidate blob mostly on its own. Its main failure (S11b,
S15a-c) is relational: it keeps a confident, bright blob far away and drops the real tumour. Here a set transformer
sees all candidates of a patient at once (self-attention between blobs) and scores each one.
Same everything else as S3k: the same 24 clues (s5l arms_features 'B0_rad'), the same label (candidate touches the
expert mask), the same 5 outer folds (S3k folds.csv), the same threshold grid chosen by inner 3-fold patient-level
mean Dice, the same 'keep >= threshold, else the best one' rule, single candidates always kept.
Arms
    B0_rad   stored S3k per-patient Dice (reference)
    ST       set transformer: per-blob MLP (24 -> 64), 2 self-attention blocks (4 heads), per-blob logit   PRIMARY
    MLP      the same network without attention (blobs scored independently) - shows what attention adds
Fixed training recipe (no tuning): AdamW lr 1e-3, weight decay 1e-4, 150 epochs, 64 patients per batch, dropout 0.1,
features standardised on the training part (median-imputed), 3-seed ensemble (mean probability). CPU.
Pre-registered rule (decision_rule.json, written before any S19A metric), train out-of-fold, 1,080 patients:
    PASS if ST Dice<0.1 <= B0_rad Dice<0.1 - 5  AND  ST mean Dice >= B0_rad mean Dice - 0.005
Reported, no rule: Dice<0.5, paired bootstrap CIs (5,000), rescued / new failures, the 36 dropped-by-jury cases,
MLP vs ST, validation (120; fitted on all 1,080, threshold by inner CV).
Outputs (<out>): decision_rule.json, per_patient.csv, thresholds.json, summary.csv, verdict.json
Usage (server, cids env):  python -u scripts/s19a_set_jury.py
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

RULE = dict(primary="ST", reference="B0_rad (S3k)", rule="ST Dice<0.1 <= B0_rad - 5 AND ST mean Dice >= B0_rad - 0.005",
            recipe=dict(dim=64, heads=4, blocks=2, dropout=0.1, lr=1e-3, wd=1e-4, epochs=150, batch=64, seeds=3),
            label="PRE-REGISTERED", note="written 26 Dec 2026 before any S19A metric")
HP = RULE["recipe"]


# ------------------------------------------------------------------------------------------ model
def make_net(n_in, attention=True):
    import torch
    from torch import nn

    class SetJury(nn.Module):
        def __init__(self):
            super().__init__()
            d = HP["dim"]
            self.emb = nn.Sequential(nn.Linear(n_in, d), nn.GELU(), nn.Linear(d, d))
            self.blocks = nn.ModuleList()
            if attention:
                for _ in range(HP["blocks"]):
                    self.blocks.append(nn.TransformerEncoderLayer(d, HP["heads"], 2 * d, HP["dropout"],
                                                                  batch_first=True, norm_first=True))
            self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))

        def forward(self, x, pad):                      # x (B, K, F), pad (B, K) True = padding
            h = self.emb(x)
            for b in self.blocks:
                h = b(h, src_key_padding_mask=pad)
            return self.head(h).squeeze(-1)

    return SetJury()


def to_batch(pats, cols, mu, sd, kmax=5):
    X = np.zeros((len(pats), kmax, len(cols)), np.float32)
    Y = np.zeros((len(pats), kmax), np.float32)
    pad = np.ones((len(pats), kmax), bool)
    for i, p in enumerate(pats):
        f = p["feats"][cols].to_numpy(float)
        f = np.where(np.isnan(f), mu, f)
        n = min(len(f), kmax)
        X[i, :n] = ((f - mu) / sd)[:n]
        Y[i, :n] = (p["tgt"]["I"][:n] > 0)
        pad[i, :n] = False
    return X, Y, pad


def standardiser(pats, cols):
    F = np.vstack([p["feats"][cols].to_numpy(float) for p in pats if p["K"] > 0])
    mu = np.nanmedian(F, 0)
    F = np.where(np.isnan(F), mu, F)
    sd = F.std(0)
    return mu, np.where(sd < 1e-8, 1.0, sd)


def fit_predict(train, test, cols, attention, seed):
    """Train on train patients (K >= 1), return {cid: per-candidate probability} for test patients."""
    import torch
    torch.manual_seed(seed); np.random.seed(seed)
    tr = [p for p in train if p["K"] > 0]
    mu, sd = standardiser(tr, cols)
    X, Y, P = map(torch.from_numpy, to_batch(tr, cols, mu, sd))
    net = make_net(len(cols), attention)
    opt = torch.optim.AdamW(net.parameters(), lr=HP["lr"], weight_decay=HP["wd"])
    lossf = torch.nn.BCEWithLogitsLoss(reduction="none")
    g = torch.Generator().manual_seed(seed)
    for _ in range(HP["epochs"]):
        net.train()
        for idx in torch.randperm(len(tr), generator=g).split(HP["batch"]):
            out = net(X[idx], P[idx])
            l = (lossf(out, Y[idx]) * (~P[idx])).sum() / (~P[idx]).sum()
            opt.zero_grad(); l.backward(); opt.step()
    net.eval()
    te = [p for p in test if p["K"] > 0]
    Xt, _, Pt = map(torch.from_numpy, to_batch(te, cols, mu, sd))
    with torch.no_grad():
        pr = torch.sigmoid(net(Xt, Pt)).numpy()
    return {p["cid"]: pr[i, :p["K"]] for i, p in enumerate(te)}


def ensemble(train, test, cols, attention, seed0):
    runs = [fit_predict(train, test, cols, attention, seed0 + 17 * s) for s in range(HP["seeds"])]
    return {c: np.mean([r[c] for r in runs], 0) for c in runs[0]}


# ------------------------------------------------------------------------------------------ selection
def decide(p, sc, t, keep_threshold):
    if p["K"] == 0:
        return np.zeros(0, bool)
    if p["K"] == 1:
        return np.ones(1, bool)
    return keep_threshold(sc, t)


def choose_threshold(pats, cols, attention, seed, C, S):
    """Inner 3-fold patient-level mean Dice over the S3k probability grid (ties: first = lowest threshold)."""
    fold = S.assign_folds([p["cid"] for p in pats], C["inner_folds"], seed)
    sc = {}
    for f in range(C["inner_folds"]):
        sc.update(ensemble([p for p in pats if fold[p["cid"]] != f], [p for p in pats if fold[p["cid"]] == f],
                           cols, attention, seed + f))
    g = C["prob_threshold_grid"]
    best = None
    for t in np.round(np.arange(g["start"], g["stop"] + 1e-9, g["step"]), 6):
        d = np.mean([S.dice_counts(p["tgt"], decide(p, sc.get(p["cid"]), t, S.keep_threshold)) for p in pats])
        if best is None or d > best[0] + 1e-12:
            best = (d, float(t))
    return best[1]


def boot(a, b, n=5000, seed=0, fn=np.mean):
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a), np.asarray(b)
    idx = rng.integers(0, len(a), (n, len(a)))
    d = np.array([fn(b[i]) - fn(a[i]) for i in idx])
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def verdict(ref, st):
    f_ok = int((st < 0.1).sum()) <= int((ref < 0.1).sum()) - 5
    d_ok = float(st.mean()) >= float(ref.mean()) - 0.005
    return dict(rule=RULE, failures_ok=bool(f_ok), dice_ok=bool(d_ok), PASS=bool(f_ok and d_ok),
                B0_rad=dict(mean=float(ref.mean()), fail01=int((ref < 0.1).sum())),
                ST=dict(mean=float(st.mean()), fail01=int((st < 0.1).sum())))


# ------------------------------------------------------------------------------------------ main
def main(argv=None):
    import torch
    import s3i_subset_jury as S
    import s3j_selection_tradeoff as J
    import s5l_feature_groups as L
    ap = argparse.ArgumentParser()
    O = ROOT / "outputs"
    ap.add_argument("--s3k", default=str(O / "s3k_radiomics"))
    ap.add_argument("--config", default=str(ROOT / "configs" / "s3i_subset_jury.json"))
    ap.add_argument("--audit", default=str(O / "s11a_failure_audit" / "per_patient.csv"),
                    help="optional: S11A per-patient causes (dropped-by-jury cases)")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="tests only")
    ap.add_argument("--out", default=str(O / "s19a_set_jury"))
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads)
    out = Path(a.out).expanduser(); out.mkdir(parents=True, exist_ok=True)
    if not (out / "decision_rule.json").exists():
        (out / "decision_rule.json").write_text(json.dumps(RULE, indent=1))          # frozen before any metric
    C = json.loads(Path(a.config).expanduser().read_text())
    _, FB, _ = L.arms_features(C)
    s3k = Path(a.s3k).expanduser()
    train = J.load_patients(s3k / "train_oof_table.csv", FB, C["forbidden_features"])
    val = J.load_patients(s3k / "val_table.csv", FB, C["forbidden_features"])
    if a.limit:
        train, val = train[:a.limit], val[:max(10, a.limit // 5)]
    folds = dict(pd.read_csv(s3k / "folds.csv")[["cache_id", "outer_fold"]].values)
    ref = pd.read_csv(s3k / "per_patient.csv")
    print(f"S19A set jury | {len(train)} train OOF + {len(val)} val patients | {len(FB)} clues", flush=True)

    rows, thr, t0 = [], {}, time.time()
    for arm, att in (("ST", True), ("MLP", False)):
        thr[arm] = {}
        for f in range(C["outer_folds"]):
            seed = C["seed"] + 101 * (f + 1)
            tr = [p for p in train if folds[p["cid"]] != f]
            te = [p for p in train if folds[p["cid"]] == f]
            t = choose_threshold(tr, FB, att, seed, C, S)
            sc = ensemble(tr, te, FB, att, seed)
            thr[arm][f] = t
            for p in te:
                m = decide(p, sc.get(p["cid"]), t, S.keep_threshold)
                rows.append(dict(split="train_oof", cache_id=p["cid"], arm=arm, dice=S.dice_counts(p["tgt"], m),
                                 kept=int(m.sum()), outer_fold=f))
            print(f"  {arm} outer fold {f}: threshold {t} | {(time.time() - t0) / 60:.1f} min", flush=True)
        t = choose_threshold(train, FB, att, C["seed"], C, S)
        sc = ensemble(train, val, FB, att, C["seed"])
        thr[arm]["val"] = t
        for p in val:
            m = decide(p, sc.get(p["cid"]), t, S.keep_threshold)
            rows.append(dict(split="val", cache_id=p["cid"], arm=arm, dice=S.dice_counts(p["tgt"], m),
                             kept=int(m.sum()), outer_fold=-1))
    df = pd.DataFrame(rows)
    (out / "thresholds.json").write_text(json.dumps(thr, indent=1))
    w = df.pivot_table(index=["split", "cache_id"], columns="arm", values="dice").reset_index()
    r = ref.set_index(["split", "cache_id"]).B0_rad_dice
    w["B0_rad"] = [r.get((s, c), np.nan) for s, c in zip(w.split, w.cache_id)]
    w.to_csv(out / "per_patient.csv", index=False)

    summ = []
    for split in ("train_oof", "val"):
        g = w[w.split == split].dropna(subset=["B0_rad"])
        for arm in ("B0_rad", "ST", "MLP"):
            x = g[arm].to_numpy()
            e = dict(split=split, arm=arm, n=len(g), mean_dice=float(x.mean()), fail01=int((x < 0.1).sum()),
                     fail05=int((x < 0.5).sum()))
            if arm != "B0_rad":
                b = g.B0_rad.to_numpy()
                e.update(d_mean=float(x.mean() - b.mean()), d_mean_ci=boot(b, x),
                         d_fail01=int((x < 0.1).sum() - (b < 0.1).sum()),
                         d_fail01_ci=boot(b < 0.1, x < 0.1, fn=np.sum),
                         rescued=int(((b < 0.1) & (x >= 0.1)).sum()), new_fail=int(((b >= 0.1) & (x < 0.1)).sum()))
            summ.append(e)
    s = pd.DataFrame(summ)
    s.to_csv(out / "summary.csv", index=False)
    g = w[w.split == "train_oof"].dropna(subset=["B0_rad"])
    v = verdict(g.B0_rad.to_numpy(), g.ST.to_numpy())
    au = Path(a.audit).expanduser()
    if au.exists():
        aud = pd.read_csv(au)
        col = next((c for c in ("cause", "failure_cause", "mechanism") if c in aud.columns), None)
        if col:
            drop = set(aud.loc[aud[col].astype(str).str.contains("drop", case=False), "cache_id"])
            gd = g[g.cache_id.isin(drop)]
            v["dropped_by_jury"] = dict(n=len(gd), rescued_ST=int((gd.ST >= 0.1).sum()),
                                        rescued_MLP=int((gd.MLP >= 0.1).sum()))
    (out / "verdict.json").write_text(json.dumps(v, indent=1, default=str))
    pd.set_option("display.width", 220)
    print("\n" + s.to_string(index=False))
    print("\n" + json.dumps({k: v[k] for k in v if k != "rule"}, indent=1, default=str))
    print(f"-> {out}")


if __name__ == "__main__":
    main()

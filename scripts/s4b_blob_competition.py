"""S4b: Blob Competition Layer on the radiomics jury (development data only, CPU).

Question (frozen before fitting)
    Does letting a patient's candidate blobs be scored *together* (self-attention across the candidates of one
    patient) improve selection over the current radiomics jury B0_rad, which scores each candidate alone?

Arms (identical patients, candidates, 24 clues, outer folds and seeds as S3k)
    B0_rad      reference: reproduced exactly as in S3k (HistGradientBoosting on 24 clues, inner-fold threshold).
                Parity with outputs/s3k_radiomics/per_patient.csv is checked; the run stops if it differs.
    BC          Blob Competition: each candidate is a token [24 standardised clues]; two self-attention blocks
                across the patient's candidates; the output is a correction added to the B0_rad logit
                (score = sigmoid(logit(s_B0rad) + delta)); delta starts at exactly 0, so BC starts as B0_rad.
    BC_noattn   ablation: the same network without attention (each candidate corrected alone).
    For BC training inside a partition, the B0_rad base scores are cross-fitted (inner folds), so no
    candidate's base score comes from a model that saw its own label. Outer held-out patients get the base
    score of the partition's B0_rad model, exactly as deployed. Each BC arm = mean of 3 seeds (fixed).
    Threshold: the same rule as S3k (best inner-fold mean Dice, highest-score fallback, K=1 keeps, K=0 empty).

Frozen decision rule R13 (1,080 out-of-fold training patients; A = B0_rad, B = BC), same routes as S3k:
    Route 1: CI lower bound of mean Dice (B - A) > 0 and #Dice<0.1(B) <= #Dice<0.1(A)
    Route 2: #Dice<0.1(B) <= 0.75 * #Dice<0.1(A) and mean Dice(B) >= mean Dice(A) - 0.005
    Both:    #Dice<0.5(B) <= 1.10 * #Dice<0.5(A)
    BC qualifies if either route passes. Secondary (reported, not deciding): val mean Dice(B) >= A - 0.005;
    BC vs BC_noattn paired CI (does the comparison itself help?); candidate AUC.

Inputs (all produced by S3k; test never read)
    outputs/s3k_radiomics/{train_oof_table,val_table}.csv, folds.csv, per_patient.csv; configs/s3i_subset_jury.json
Outputs (<out>)
    decision_rule.json (written first), parity.json, arms_summary.csv, paired_comparison.csv, auc.csv,
    per_patient.csv, failure_audit.csv, fold_log.json, decision_rule_check.json, provenance.json

Usage (server, cids env)
    OMP_NUM_THREADS=4 python -u scripts/s4b_blob_competition.py --s3k ~/CIDS/outputs/s3k_radiomics \\
        --config configs/s3i_subset_jury.json --out ~/CIDS/outputs/s4b_blob_competition
    add --quick for a smoke run (2 outer folds, 5 epochs; never for the decision)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import s3i_subset_jury as S  # noqa: E402
import s3j_selection_tradeoff as J  # noqa: E402
from cids.radiomics import RAD_ALL  # noqa: E402  (15 radiomics clues, same order as S3k)

REL2 = ["rel_seg_prob", "rel_ring_cnr"]
RULE = dict(name="R13", A="B0_rad", B="BC",
            route1="CI lower bound of mean Dice (B - A) > 0 and #Dice<0.1(B) <= #Dice<0.1(A)",
            route2="#Dice<0.1(B) <= 0.75 * #Dice<0.1(A) and mean Dice(B) >= mean Dice(A) - 0.005",
            both="#Dice<0.5(B) <= 1.10 * #Dice<0.5(A)", fail_cut=0.25, margin=0.005, mid_tol=0.10,
            secondary="val mean Dice(B) >= val mean Dice(A) - 0.005; BC vs BC_noattn; candidate AUC",
            evaluated_on="train out-of-fold (1,080 patients); val reported separately, no role in the decision")
NET = dict(dim=32, heads=4, layers=2, dropout=0.1, epochs=120, lr=1e-3, weight_decay=1e-3, batch=64,
           list_weight=0.5, seeds=[0, 1, 2], kmax=5)


def md5(path) -> str:
    return hashlib.md5(Path(path).expanduser().read_bytes()).hexdigest()


# ----------------------------------------------------------------------------------------------
# reference jury, exactly as S3k
# ----------------------------------------------------------------------------------------------
def fit_b0rad(cols, part, C, seed):
    arm = J.BinaryJury("B0_rad", cols, C, weighted=False)
    tab = arm.inner_table(part, C["inner_folds"], seed)
    best = J.pick_best(tab)
    cfg = C["hgb_grid"][int(best.config_index)]
    model = arm._fit(part, cfg, seed)
    return arm, model, cfg, float(best.t)


def crossfit_base(arm, cfg, part, C, seed):
    """Base scores for every candidate of `part`, each from a B0_rad model that did not see its patient."""
    fold = S.assign_folds([p["cid"] for p in part], C["inner_folds"], seed)
    out = {}
    for f in range(C["inner_folds"]):
        m = arm._fit([p for p in part if fold[p["cid"]] != f], cfg, seed)
        for p in part:
            if fold[p["cid"]] == f and p["K"] > 0:
                out[p["cid"]] = arm.scores(m, p)
    return out


# ----------------------------------------------------------------------------------------------
# Blob Competition network
# ----------------------------------------------------------------------------------------------
class Standardiser:
    """Median fill, 1st/99th percentile clip, z-score; fitted on the training partition only."""

    def fit(self, X):
        X = np.nan_to_num(X.astype(float), nan=np.nan, posinf=1e6, neginf=-1e6)
        self.med = np.nanmedian(X, 0)
        X = np.where(np.isnan(X), self.med, X)
        self.lo, self.hi = np.percentile(X, 1, 0), np.percentile(X, 99, 0)
        X = np.clip(X, self.lo, self.hi)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        return self

    def transform(self, X):
        X = np.nan_to_num(X.astype(float), nan=np.nan, posinf=1e6, neginf=-1e6)
        X = np.where(np.isnan(X), self.med, X)
        return (np.clip(X, self.lo, self.hi) - self.mu) / self.sd


class BlobCompetition(nn.Module):
    def __init__(self, n_in, attn=True, dim=32, heads=4, layers=2, dropout=0.1):
        super().__init__()
        self.attn = attn
        self.embed = nn.Sequential(nn.Linear(n_in + 1, dim), nn.GELU(), nn.Linear(dim, dim))
        self.blocks = nn.ModuleList()
        for _ in range(layers):
            self.blocks.append(nn.ModuleDict(dict(
                att=nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True),
                n1=nn.LayerNorm(dim), ff=nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim)),
                n2=nn.LayerNorm(dim))))
        self.head = nn.Linear(dim, 1)
        nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)       # delta = 0 at start

    def forward(self, x, base_logit, pad):
        """x (B,K,F) standardised clues; base_logit (B,K); pad (B,K) True where padding."""
        h = self.embed(torch.cat([x, base_logit.unsqueeze(-1)], -1))
        for b in self.blocks:
            if self.attn:
                a, _ = b["att"](h, h, h, key_padding_mask=pad, need_weights=False)
                h = b["n1"](h + a)
            else:
                h = b["n1"](h)
            h = b["n2"](h + b["ff"](h))
        return base_logit + self.head(h).squeeze(-1)


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def pack(pats, base, std, cols, kmax):
    keep = [p for p in pats if p["K"] > 0]
    B, F = len(keep), len(cols)
    X = np.zeros((B, kmax, F), np.float32); L = np.zeros((B, kmax), np.float32)
    pad = np.ones((B, kmax), bool); y = np.zeros((B, kmax), np.float32); share = np.zeros((B, kmax), np.float32)
    for i, p in enumerate(keep):
        K = min(p["K"], kmax)
        X[i, :K] = std.transform(p["feats"][cols].to_numpy(float))[:K]
        L[i, :K] = logit(base[p["cid"]])[:K]
        pad[i, :K] = False
        I = p["tgt"]["I"][:K]
        y[i, :K] = (I > 0)
        if I.sum() > 0:
            share[i, :K] = I / I.sum()
    t = lambda a: torch.from_numpy(a)
    return [p["cid"] for p in keep], t(X), t(L), t(pad), t(y), t(share)


def train_net(pats, base, cols, attn, seed, net):
    torch.manual_seed(seed); np.random.seed(seed)
    std = Standardiser().fit(np.vstack([p["feats"][cols].to_numpy(float) for p in pats if p["K"] > 0]))
    _, X, L, pad, y, share = pack(pats, base, std, cols, net["kmax"])
    m = BlobCompetition(len(cols), attn, net["dim"], net["heads"], net["layers"], net["dropout"])
    opt = torch.optim.AdamW(m.parameters(), lr=net["lr"], weight_decay=net["weight_decay"])
    bce = nn.BCEWithLogitsLoss(reduction="none")
    n = X.shape[0]
    g = torch.Generator().manual_seed(seed)
    for _ in range(net["epochs"]):
        m.train()
        for idx in torch.randperm(n, generator=g).split(net["batch"]):
            out = m(X[idx], L[idx], pad[idx])
            valid = (~pad[idx]).float()
            l1 = (bce(out, y[idx]) * valid).sum() / valid.sum()
            has = share[idx].sum(1) > 0
            if has.any():
                lo = out[has].masked_fill(pad[idx][has], -1e4)
                l2 = -(share[idx][has] * torch.log_softmax(lo, 1)).sum(1).mean()
            else:
                l2 = out.sum() * 0
            loss = l1 + net["list_weight"] * l2
            opt.zero_grad(); loss.backward(); opt.step()
    m.eval()
    return m, std


def net_scores(models, pats, base, cols, kmax):
    """Mean probability over the seed ensemble, per patient (K>0)."""
    res = {}
    with torch.no_grad():
        probs = []
        for m, std in models:
            cids, X, L, pad, _, _ = pack(pats, base, std, cols, kmax)
            probs.append(torch.sigmoid(m(X, L, pad)).numpy())
        P = np.mean(probs, 0)
    Ks = {p["cid"]: p["K"] for p in pats}
    for i, cid in enumerate(cids):
        res[cid] = P[i, :min(Ks[cid], kmax)]
    return res


class ScoreArm:
    """Adapter so the S3k threshold rule can run on precomputed scores."""

    def __init__(self, sc):
        self.sc = sc

    def scores(self, model, p):
        return self.sc[p["cid"]]


def choose_threshold(pats, sc, C):
    """Best inner mean Dice over the S3k threshold grid; ties -> lower threshold (S3k order)."""
    best = None
    for t in S._grid(C["prob_threshold_grid"]):
        d = np.mean([0.0 if p["K"] == 0 else S.dice_counts(p["tgt"], np.ones(1, bool) if p["K"] == 1
                                                           else S.keep_threshold(sc[p["cid"]], t)) for p in pats])
        if best is None or d > best[0] + S.EPS_TIE:
            best = (d, float(t))
    return best[1], best[0]


def fit_bc(part, base, cols, attn, C, seed, net):
    """BC on one partition (base = cross-fitted B0_rad scores): inner-fold threshold -> final ensemble."""
    fold = S.assign_folds([p["cid"] for p in part], C["inner_folds"], seed + 7)
    inner = {}
    for f in range(C["inner_folds"]):
        tr = [p for p in part if fold[p["cid"]] != f]
        te = [p for p in part if fold[p["cid"]] == f and p["K"] > 0]
        models = [train_net(tr, base, cols, attn, s + seed, net) for s in net["seeds"]]
        inner.update(net_scores(models, te, base, cols, net["kmax"]))
    t, inner_dice = choose_threshold(part, inner, C)
    models = [train_net(part, base, cols, attn, s + seed, net) for s in net["seeds"]]
    return models, t, inner_dice


def decide(pats, sc, t):
    out = {}
    for p in pats:
        out[p["cid"]] = J.decide_threshold(ScoreArm(sc), None, p, t)
    return out


def candidate_auc(pats, sc):
    from sklearn.metrics import roc_auc_score
    y = np.concatenate([(p["tgt"]["I"] > 0).astype(int) for p in pats if p["K"] > 0])
    s = np.concatenate([sc[p["cid"]] for p in pats if p["K"] > 0])
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else float("nan")


def rule_check(sa, sb, ci_lo):
    mid_ok = sb["dice_lt_0_5"] <= (1 + RULE["mid_tol"]) * sa["dice_lt_0_5"]
    r1 = bool(ci_lo > 0 and sb["dice_lt_0_1"] <= sa["dice_lt_0_1"] and mid_ok)
    r2 = bool(sb["dice_lt_0_1"] <= (1 - RULE["fail_cut"]) * sa["dice_lt_0_1"]
              and sb["dice"] >= sa["dice"] - RULE["margin"] and mid_ok)
    return dict(route1_better_average=r1, route2_fewer_failures=r2, dice_lt_0_5_ok=bool(mid_ok),
                ci_lo_mean_dice_diff=float(ci_lo), dice_A=float(sa["dice"]), dice_B=float(sb["dice"]),
                fail01_A=int(sa["dice_lt_0_1"]), fail01_B=int(sb["dice_lt_0_1"]),
                fail01_route2_max=int(np.floor((1 - RULE["fail_cut"]) * sa["dice_lt_0_1"] + 1e-9)),
                fail05_A=int(sa["dice_lt_0_5"]), fail05_B=int(sb["dice_lt_0_5"]),
                fail05_max=int(np.floor((1 + RULE["mid_tol"]) * sa["dice_lt_0_5"] + 1e-9)), bc_qualifies=bool(r1 or r2))


# ----------------------------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--s3k", required=True, help="outputs/s3k_radiomics")
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--quick", action="store_true", help="smoke run: 2 outer folds, 5 epochs (never for the decision)")
    a = ap.parse_args(argv)
    s3k = Path(a.s3k).expanduser()
    if "test" in s3k.name.lower():
        raise SystemExit("refusing to read a test folder")
    C = json.loads(Path(a.config).read_text())
    net = dict(NET)
    if a.quick:
        net.update(epochs=5, seeds=[0])
    out = Path(a.out).expanduser(); out.mkdir(parents=True, exist_ok=True)
    (out / "decision_rule.json").write_text(json.dumps(dict(rule=RULE, net=net, quick=a.quick), indent=1))
    torch.set_num_threads(max(1, torch.get_num_threads()))

    cols = list(C["finder_features"]) + RAD_ALL + REL2
    S.check_whitelist(cols, C["forbidden_features"])
    train = J.load_patients(s3k / "train_oof_table.csv", cols, C["forbidden_features"])
    val = J.load_patients(s3k / "val_table.csv", cols, C["forbidden_features"])
    if {p["cid"] for p in train} & {p["cid"] for p in val}:
        raise SystemExit("train and val share patients")
    if max(p["K"] for p in train + val) > net["kmax"]:
        raise SystemExit(f"a patient has more than {net['kmax']} candidates")
    folds = S.assign_folds([p["cid"] for p in train], C["outer_folds"], C["seed"])
    ref_folds = pd.read_csv(s3k / "folds.csv")
    if dict(zip(ref_folds.cache_id, ref_folds.outer_fold)) != folds:
        raise SystemExit("outer folds differ from S3k folds.csv")
    n_outer = 2 if a.quick else C["outer_folds"]
    print(f"S4b | train {len(train)} | val {len(val)} | {len(cols)} clues | outer folds {n_outer} | "
          f"epochs {net['epochs']} | seeds {net['seeds']}", flush=True)

    arms = ("B0_rad", "BC", "BC_noattn")
    dec = {s: {n: {} for n in arms} for s in ("train_oof", "val")}
    sco = {s: {n: {} for n in arms} for s in ("train_oof", "val")}
    flog = []

    def run_partition(part, held, split, seed):
        arm, model, cfg, t0 = fit_b0rad(cols, part, C, seed)
        base_held = {p["cid"]: arm.scores(model, p) for p in held if p["K"] > 0}
        sco[split]["B0_rad"].update(base_held)
        dec[split]["B0_rad"].update({p["cid"]: J.decide_threshold(arm, model, p, t0) for p in held})
        lg = dict(B0_rad=dict(config=cfg, threshold=t0))
        base_part = crossfit_base(arm, cfg, part, C, seed)
        for name, attn in (("BC", True), ("BC_noattn", False)):
            t1 = time.time()
            models, t, idice = fit_bc(part, base_part, cols, attn, C, seed, net)
            sc = net_scores(models, [p for p in held if p["K"] > 0], base_held, cols, net["kmax"])
            sco[split][name].update(sc)
            dec[split][name].update(decide(held, sc, t))
            lg[name] = dict(threshold=t, inner_dice=idice, seconds=round(time.time() - t1, 1))
        return lg

    for f in range(n_outer):
        part = [p for p in train if folds[p["cid"]] != f]
        held = [p for p in train if folds[p["cid"]] == f]
        lg = run_partition(part, held, "train_oof", C["seed"] + 101 * (f + 1))
        flog.append(dict(fold=f, **lg))
        print(f"outer fold {f}: " + " | ".join(f"{k} t={v.get('threshold')}" for k, v in lg.items()), flush=True)
    evaluated = [p for p in train if folds[p["cid"]] < n_outer]

    # parity with S3k (full run only)
    ref = pd.read_csv(s3k / "per_patient.csv")
    ref = ref[ref.split == "train_oof"].set_index("cache_id").B0_rad_dice
    mine = pd.Series({p["cid"]: S.dice_counts(p["tgt"], dec["train_oof"]["B0_rad"][p["cid"]]) for p in evaluated})
    diff = float((mine - ref.reindex(mine.index)).abs().max())
    parity = dict(max_abs_diff_train_oof=diff, n=len(mine), ok=bool(diff < 1e-9))
    (out / "parity.json").write_text(json.dumps(parity, indent=1))
    print(f"PARITY B0_rad vs S3k (train OOF): max |diff| = {diff:.2e} over {len(mine)} patients", flush=True)
    if not parity["ok"] and not a.quick:
        raise SystemExit("B0_rad does not reproduce S3k: stopping before any comparison")

    lg = run_partition(train, val, "val", C["seed"])
    flog.append(dict(fold="final_for_val", **lg))
    (out / "fold_log.json").write_text(json.dumps(flog, indent=1, default=float))

    summ, comp, aucs, pp, aud = [], [], [], [], []
    verdict = None
    for split, pats in (("train_oof", evaluated), ("val", val)):
        rows = {n: J.summarise(pats, dec[split][n], split, n) for n in arms}
        summ += list(rows.values())
        d = {n: np.array([S.dice_counts(p["tgt"], dec[split][n][p["cid"]]) for p in pats]) for n in arms}
        for b, a_ in (("BC", "B0_rad"), ("BC_noattn", "B0_rad"), ("BC", "BC_noattn")):
            c = S.compare(b, a_, d[b], d[a_], C, "all"); c["split"] = split; comp.append(c)
            if split == "train_oof" and (b, a_) == ("BC", "B0_rad"):
                verdict = rule_check(rows["B0_rad"], rows["BC"], c["ci95_lo"])
        aucs.append(dict(split=split, **{f"auc_{n}": candidate_auc(pats, sco[split][n]) for n in arms}))
        for i, p in enumerate(pats):
            pp.append(dict(split=split, cache_id=p["cid"], collection=p["coll"], K=p["K"],
                           **{f"{n}_dice": d[n][i] for n in arms},
                           **{f"{n}_subset": S.mask_str(p, dec[split][n][p["cid"]]) for n in arms}))
            if (d["B0_rad"][i] < 0.1) != (d["BC"][i] < 0.1):
                aud.append(dict(split=split, cache_id=p["cid"], change="rescued" if d["BC"][i] >= 0.1 else "harmed",
                                dice_B0_rad=d["B0_rad"][i], dice_BC=d["BC"][i]))
    if verdict is not None:
        vrow = {r["policy"]: r for r in summ if r["split"] == "val"}
        verdict["val_secondary_ok"] = bool(vrow["BC"]["dice"] >= vrow["B0_rad"]["dice"] - RULE["margin"])
        verdict["quick_smoke_run"] = a.quick
    pd.DataFrame(summ).to_csv(out / "arms_summary.csv", index=False)
    pd.DataFrame(comp).to_csv(out / "paired_comparison.csv", index=False)
    pd.DataFrame(aucs).to_csv(out / "auc.csv", index=False)
    pd.DataFrame(pp).to_csv(out / "per_patient.csv", index=False)
    pd.DataFrame(aud).to_csv(out / "failure_audit.csv", index=False)
    (out / "decision_rule_check.json").write_text(json.dumps(verdict, indent=1))
    prov = dict(script="scripts/s4b_blob_competition.py", config=C, rule=RULE, net=net, clues=cols,
                inputs={n: dict(path=str(s3k / n), md5=md5(s3k / n)) for n in
                        ("train_oof_table.csv", "val_table.csv", "folds.csv", "per_patient.csv")},
                note="Development only (train OOF + val). Test not read.")
    (out / "provenance.json").write_text(json.dumps(prov, indent=1, default=float))

    pd.set_option("display.width", 200)
    cs = ["split", "policy", "dice", "dice_median", "dice_lt_0_1", "dice_lt_0_5", "kept_n"]
    print("\n" + pd.DataFrame(summ)[cs].round(4).to_string(index=False))
    print("\npaired comparisons (patient bootstrap):")
    print(pd.DataFrame(comp)[["split", "comparison", "mean_diff", "ci95_lo", "ci95_hi", "better", "worse",
                              "new_fail_lt_0.1", "rescued_lt_0.1"]].round(4).to_string(index=False))
    print("\ncandidate AUC:\n" + pd.DataFrame(aucs).round(4).to_string(index=False))
    print("\nR13 (train OOF):", json.dumps(verdict, indent=1))
    tag = " (QUICK SMOKE RUN: not a decision)" if a.quick else ""
    print(f"\nVERDICT{tag}: {'BC QUALIFIES' if verdict['bc_qualifies'] else 'keep B0_rad (BC does not qualify)'}")
    print(f"-> {out}")


if __name__ == "__main__":
    main()

"""S7b (N2a + N2b): can a few patients of a NEW hospital fix the SEGMENTER, and is ISPY2's gap hospital shift or
data size?

S7a showed that the jury transfers without adaptation and that the new-hospital gap sits in the segmenter
(ISPY2: in-hospital 0.791, unadapted pipeline 0.676, even a perfect blob choice only 0.712).

N2a feasibility (GPU, expert masks = the best possible labels)
    start      the SegResNet trained WITHOUT hospital H (outputs/lohodev/seg_<H>/best.pt)
    patients   S7a's split and draws: H's adaptation pool / untouched evaluation half (s7a split.csv), N = 5, 20,
               40 patients of draw d = the first N of permutation seed 100 + d of the pool (exactly S7a's patients),
               draws 0, 1, 2. Hospitals ISPY2, NACT, DUKE (ISPY1 has no gap).
    recipe     FIXED before any result: AdamW lr 5e-5 (constant), weight decay 1e-5, 400 steps, each step one patient
               x 4 random 96^3 patches (S1 PatchDataset), steps alternate target / source patient (replay of H's
               S1 training patients), DiceCE as S1, AMP, gradient clip 12, seed 1000 + 10 N + d
    output     probability map of every evaluation-half patient (S1 format: mask + prob uint8)
N2b matched-size control (GPU, S1 recipe, 100 epochs)
    split column matched_ISPY2: 316 train + 35 val (= lohodev_ISPY2 sizes) drawn (seed 0) from all development
    patients except ISPY2's evaluation half -> includes ISPY2 pool patients; heldout = ISPY2's evaluation half.
    Trained with scripts/s1_train_segresnet.py (command printed by --step matched_split).
Evaluation (CPU): candidates + clues (S5p code), the UNADAPTED source jury of S7a (same recipe and seed), on the
    evaluation halves. Measures: tumour coverage by the blobs (sum of tumour voxels inside the top-5 blobs / tumour
    voxels), perfect-choice ceiling, pipeline Dice (jury), SegResNet raw Dice, Dice < 0.1.
Frozen rule (segmenter_adapt_rule.json, written before any fit)
    B   ISPY2 + NACT evaluation halves pooled: fine-tuning with N = 20 or N = 40 (two tests, Holm) improves pipeline
        Dice over no fine-tuning (per-patient Dice averaged over the draws; one-sided paired bootstrap p, 5000,
        seed 0), OR >= 20% fewer patients with Dice < 0.1 (counts averaged over draws) and Dice >= no-tuning - 0.005.
    DUKE (no transfer gap): reported separately as a no-harm check. N2b: descriptive.
Usage (server)
    CUDA_VISIBLE_DEVICES=0 python -u scripts/s7b_segmenter_adapt.py --step finetune --hospitals ISPY2 --cache_root ~/data
    CUDA_VISIBLE_DEVICES=1 python -u scripts/s7b_segmenter_adapt.py --step finetune --hospitals NACT,DUKE --cache_root ~/data
    python -u scripts/s7b_segmenter_adapt.py --step matched_split      (writes configs/splits_matched.csv, prints the S1 command)
    python -u scripts/s7b_segmenter_adapt.py --step evaluate --cache_root ~/data --workers 16      (vlm env)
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
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))

HOSPITALS = ["DUKE", "ISPY1", "ISPY2", "NACT"]
FT_HOSPITALS = ["ISPY2", "NACT", "DUKE"]
NS = [5, 20, 40]
DRAWS = 3
STEPS, LR, WD, PATCH, NPATCH = 400, 5e-5, 1e-5, 96, 4
TESTS = [20, 40]
RULE = dict(
    B="ISPY2 + NACT evaluation halves pooled: fine-tuning with N = 20 or N = 40 (two tests, Holm) improves pipeline "
      "Dice over no fine-tuning (per-patient Dice averaged over 3 draws; one-sided paired bootstrap p, 5000, seed 0), "
      "OR >= 20% fewer patients with Dice < 0.1 (counts averaged over draws) and Dice >= no-tuning - 0.005",
    recipe=f"start lohodev/seg_<H>/best.pt; AdamW lr {LR} constant, wd {WD}, {STEPS} steps, one patient x {NPATCH} "
           f"patches of {PATCH}^3 per step, steps alternate target / source (H's S1 training patients), DiceCE, AMP, "
           "clip 12, seed 1000 + 10 N + d",
    patients="S7a split.csv pool / evaluation; N patients of draw d = first N of permutation seed 100 + d (as S7a)",
    jury="unadapted source jury of S7a (S3k recipe on the other hospitals, seed = config seed + 1000 + hospital index)",
    measures="coverage, perfect ceiling, pipeline Dice, raw SegResNet Dice, Dice < 0.1",
    DUKE="no transfer gap: no-harm check, reported separately",
    N2b="matched-size control: 316 train + 35 val from all development patients except ISPY2's evaluation half, "
        "S1 recipe 100 epochs, scored on ISPY2's evaluation half (descriptive)",
    data="development patients only; official test never read")


class Draws:
    """Step j -> patient idx[j] with fresh random patches (PatchDataset's patches depend on (seed, epoch, i), so
    the epoch is set to the step number; otherwise a repeated patient would give identical patches)."""

    def __init__(self, base, idx):
        self.base, self.idx = base, [int(i) for i in idx]

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, j):
        self.base.set_epoch(j)
        return self.base[self.idx[j]]


def run_name(h, n, d):
    return f"{h}_N{n}_d{d}"


def pool_eval(s7a, h):
    sp = pd.read_csv(Path(s7a) / "split.csv")
    sp = sp[sp.hospital == h]
    return list(sp[sp.part == "pool"].cache_id), list(sp[sp.part == "evaluation"].cache_id)


def adapt_ids(pool, n, d):
    order = np.random.default_rng(100 + d).permutation(len(pool))           # = S7a's draw
    return [pool[i] for i in order[:min(n, len(pool))]]


# ----------------------------------------------------------------------------------------------
# GPU: fine-tune + predict
# ----------------------------------------------------------------------------------------------
def step_finetune(a, out):
    import torch
    from monai.losses import DiceCELoss
    from torch.utils.data import DataLoader
    import s1_train_segresnet as S1
    from cids.data.cache import find_cache_root
    from cids.data.volumes import PatchDataset, VolumeDataset, unpad
    from cids.models.segresnet_text import TextSegResNet
    dev = S1.DEV
    root = find_cache_root(str(Path(a.cache_root).expanduser()))
    sp = pd.read_csv(a.splits)
    if ((sp.split == "test") & sp[[f"lohodev_{h}" for h in HOSPITALS]].ne("excluded").any(axis=1)).any():
        raise SystemExit("split file puts official test patients into use: refused")
    for h in [x for x in a.hospitals.split(",") if x]:
        pool, ev = pool_eval(a.s7a, h)
        src = S1.cases_for(sp[sp[f"lohodev_{h}"] == "train"], "train", root)
        evc = S1.cases_for(sp[sp.cache_id.isin(ev)], "eval", root)
        if len(evc) != len(ev):
            raise SystemExit(f"{h}: {len(ev) - len(evc)} evaluation patients missing in the cache")
        if a.smoke:
            evc = evc[:3]
        bypid = {c: p for c, p in S1.cases_for(sp[sp.cache_id.isin(pool)], "pool", root)}
        for n in ([5] if a.smoke else NS):
            for d in range(1 if a.smoke else DRAWS):
                rd = out / "runs" / run_name(h, n, d)
                if (rd / "done.json").exists():
                    print(f"  {rd.name} done, skipping", flush=True); continue
                rd.mkdir(parents=True, exist_ok=True); (rd / "pred").mkdir(exist_ok=True)
                ids = adapt_ids(pool, n, d)
                seed = 1000 + 10 * n + d
                torch.manual_seed(seed); np.random.seed(seed)
                model = TextSegResNet(text=False).to(dev)
                model.load_state_dict(torch.load(Path(a.lohodev).expanduser() / f"seg_{h}" / "best.pt",
                                                 map_location=dev, weights_only=False))
                loss_fn = DiceCELoss(sigmoid=True, squared_pred=True, smooth_nr=1e-5, smooth_dr=1e-5)
                opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
                amp = dev == "cuda"
                scaler = torch.amp.GradScaler(dev, enabled=amp)
                half = 10 if a.smoke else STEPS // 2
                mk = lambda cases, s: DataLoader(
                    Draws(PatchDataset(cases, PATCH, NPATCH, seed=s),
                          np.random.default_rng(s).integers(len(cases), size=half)),
                    batch_size=None, shuffle=False, num_workers=a.workers,
                    collate_fn=S1._identity, worker_init_fn=S1._worker_init)
                tgt_dl = mk([(c, bypid[c]) for c in ids], seed)
                src_dl = mk(src, seed + 1)
                model.train(); t0 = time.time(); losses = []
                for it_t, it_s in zip(tgt_dl, src_dl):
                    for item in (it_t, it_s):
                        x = item["image"].to(dev, non_blocking=True); y = item["label"].to(dev, non_blocking=True)
                        with torch.autocast(dev, dtype=torch.float16, enabled=amp):
                            loss = loss_fn(model(x).float(), y)
                        opt.zero_grad(set_to_none=True)
                        scaler.scale(loss).backward(); scaler.unscale_(opt)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 12.0)
                        scaler.step(opt); scaler.update(); losses.append(loss.item())
                t_train = time.time() - t0
                model.eval()
                dl = DataLoader(VolumeDataset(evc, PATCH), batch_size=None, num_workers=2,
                                collate_fn=S1._identity, worker_init_fn=S1._worker_init)
                raw = []
                for item in dl:
                    prob = unpad(S1.predict_volume(model, item["image"], None, PATCH, amp, 0.5), item["pads"])
                    gt = item["label"].numpy() > 0; m = prob > 0.5
                    s_ = m.sum() + gt.sum()
                    raw.append(dict(cache_id=item["cid"], raw_dice=float(2 * (m & gt).sum() / s_) if s_ else 1.0))
                    np.savez_compressed(rd / "pred" / f"{item['cid']}.npz", mask=m.astype(np.uint8),
                                        prob=np.round(prob * 255).astype(np.uint8))
                pd.DataFrame(raw).to_csv(rd / "raw.csv", index=False)
                info = dict(hospital=h, N=n, draw=d, n_used=len(ids), adapt=ids, seed=seed, train_min=t_train / 60,
                            loss_first50=float(np.mean(losses[:50])), loss_last50=float(np.mean(losses[-50:])),
                            raw_dice_mean=float(pd.DataFrame(raw).raw_dice.mean()),
                            total_min=(time.time() - t0) / 60)
                (rd / "done.json").write_text(json.dumps(info, indent=1))
                print(f"  {rd.name}: train {t_train / 60:.1f} min | loss {info['loss_first50']:.3f} -> "
                      f"{info['loss_last50']:.3f} | raw Dice {info['raw_dice_mean']:.4f} | {info['total_min']:.1f} min",
                      flush=True)


# ----------------------------------------------------------------------------------------------
# matched-size control split (N2b)
# ----------------------------------------------------------------------------------------------
def step_matched_split(a, out):
    sp = pd.read_csv(a.splits)
    _, ev = pool_eval(a.s7a, "ISPY2")
    ref = sp.lohodev_ISPY2
    n_tr, n_va = int((ref == "train").sum()), int((ref == "val").sum())
    cand = sp[(sp.split != "test") & ~sp.cache_id.isin(ev)].cache_id.to_numpy()
    rng = np.random.default_rng(0)
    pick = rng.permutation(cand)
    col = pd.Series("excluded", index=sp.index)
    col[sp.cache_id.isin(pick[:n_tr])] = "train"
    col[sp.cache_id.isin(pick[n_tr:n_tr + n_va])] = "val"
    col[sp.cache_id.isin(ev)] = "heldout"
    col[sp.split == "test"] = "excluded"
    sp["matched_ISPY2"] = col.to_numpy()
    f = Path(a.matched_splits)
    sp.to_csv(f, index=False)
    tr = sp[sp.matched_ISPY2 == "train"]
    print(f"-> {f}: train {n_tr} (ISPY2 {int((tr.collection == 'ISPY2').sum())}) | val {n_va} | heldout {len(ev)}")
    print("train it (one GPU, about 8-10 h):\n  CUDA_VISIBLE_DEVICES=0 python -u scripts/s1_train_segresnet.py --cache_root ~/data "
          f"--splits {f} --split_col matched_ISPY2 --eval_split heldout --epochs 100 --save_prob --time_budget_h 30 "
          "--seed 42 --out outputs/s7b_matched/seg_matched_ISPY2")


# ----------------------------------------------------------------------------------------------
# CPU: candidates + jury + summary
# ----------------------------------------------------------------------------------------------
def step_evaluate(a, out):
    from concurrent.futures import ProcessPoolExecutor
    from cids.data.cache import find_cache_root
    import s3i_subset_jury as S
    import s3j_selection_tradeoff as J
    import s3k_radiomics_matched as K
    import s5l_feature_groups as L
    import s5p_loho_pipeline as P
    import s7a_newhospital_jury as N7
    root = find_cache_root(str(Path(a.cache_root).expanduser()))
    sp = pd.read_csv(a.splits).set_index("cache_id")
    C = json.loads(Path(a.config).expanduser().read_text())
    _, FB, _ = L.arms_features(C)
    s3k, s5p = Path(a.s3k).expanduser(), Path(a.s5p).expanduser()
    dev = [p for s in ("train_oof", "val") for p in J.load_patients(s3k / f"{s}_table.csv", FB, C["forbidden_features"])]
    runs = sorted(p.parent for p in (out / "runs").glob("*/done.json"))
    mdir = Path(a.matched_out).expanduser() / "heldout_pred"
    if mdir.exists() and any(mdir.glob("*.npz")):
        runs.append(mdir)
    juries, rows = {}, []

    def cpath(c):
        return root / ("train" if sp.loc[c, "official"] == "train" else "val") / f"{c}.npz"

    for rd in runs:
        matched = rd == mdir
        info = dict(hospital="ISPY2", N="matched", draw=0) if matched else json.loads((rd / "done.json").read_text())
        h = info["hospital"]
        _, ev = pool_eval(a.s7a, h)
        if not matched:
            ev = list(pd.read_csv(rd / "raw.csv").cache_id)          # (all of them, or the smoke subset)
        tab = (out / "tables" / ("matched_ISPY2" if matched else rd.name)).with_suffix(".csv")
        if not tab.exists():
            tab.parent.mkdir(parents=True, exist_ok=True)
            cdir = out / "cases" / tab.stem; cdir.mkdir(parents=True, exist_ok=True)
            pdir = rd if matched else rd / "pred"
            jobs = [(c, str(cpath(c)), str(pdir / f"{c}.npz"), str(cdir / f"{c}.npz")) for c in ev]
            r_, q_ = [], []
            with ProcessPoolExecutor(a.workers) as ex:
                for r, q in ex.map(P._case, jobs, chunksize=4):
                    r_ += r; q_ += q
            P.assemble(r_, q_).to_csv(tab, index=False)
        if h not in juries:
            i = HOSPITALS.index(h)
            src = [p for p in dev if S.collection_of(p["cid"]) != h]
            arm, model, t, _ = K.fit_arm("unadapted", FB, src, C, C["seed"] + 1000 + i)
            juries[h] = (arm, model, t)
        arm, model, t = juries[h]
        if matched:
            raw = pd.read_csv(rd.parent / "heldout_metrics.csv").set_index("cache_id").dice.rename("raw_dice")
        else:
            raw = pd.read_csv(rd / "raw.csv").set_index("cache_id").raw_dice
        for p in J.load_patients(tab, FB, C["forbidden_features"]):
            m = J.decide_threshold(arm, model, p, t)
            G = p["tgt"]["G"]
            rows.append(dict(hospital=h, N=info["N"], draw=info["draw"], cache_id=p["cid"],
                             pipeline=S.dice_counts(p["tgt"], m),
                             perfect=S.dice_counts(p["tgt"], L.simple_rules(p)["perfect"]),
                             coverage=float(p["tgt"]["I"].sum() / G) if G > 0 else np.nan,
                             raw=float(raw.get(p["cid"], np.nan))))
        print(f"  {tab.stem}: {len(ev)} evaluation patients", flush=True)
    # N = 0: the held-out SegResNet itself (S5p tables, restricted to the evaluation halves)
    seen = {r["cache_id"] for r in rows}
    for h in FT_HOSPITALS:
        _, ev = pool_eval(a.s7a, h); evs = set(ev) if not a.smoke else set(ev) & seen
        ref = pd.read_csv(s5p / "per_patient_subsets.csv").set_index("cache_id")
        for p in J.load_patients(s5p / f"{h}_table.csv", FB, C["forbidden_features"]):
            if p["cid"] not in evs:
                continue
            G = p["tgt"]["G"]
            rows.append(dict(hospital=h, N=0, draw=0, cache_id=p["cid"], pipeline=float(ref.loc[p["cid"], "loho_B0_rad_dice"]),
                             perfect=float(ref.loc[p["cid"], "perfect_dice"]),
                             coverage=float(p["tgt"]["I"].sum() / G) if G > 0 else np.nan,
                             raw=float(ref.loc[p["cid"], "segresnet_raw_dice"]),
                             inhospital=float(ref.loc[p["cid"], "inhospital_B0_rad_dice"])))
    df = pd.DataFrame(rows); df.to_csv(out / "per_patient.csv", index=False)
    df["Nk"] = df.N.astype(str)
    summ = (df.groupby(["hospital", "Nk", "cache_id"])[["pipeline", "perfect", "coverage", "raw"]].mean()
            .groupby(["hospital", "Nk"]).mean())
    fails = df.assign(f=df.pipeline < 0.1).groupby(["hospital", "Nk", "draw"]).f.sum().groupby(["hospital", "Nk"]).mean()
    summ["fail01"] = fails
    summ.to_csv(out / "summary.csv")
    # rule B: ISPY2 + NACT pooled
    base = df[(df.N.astype(str) == "0") & df.hospital.isin(["ISPY2", "NACT"])].set_index("cache_id").pipeline
    tests = []
    for n in TESTS:
        g = df[(df.N.astype(str) == str(n)) & df.hospital.isin(["ISPY2", "NACT"])]
        if g.empty:
            tests.append(dict(test=f"N={n}", available=False)); continue
        m = g.groupby("cache_id").pipeline.mean(); b = base.reindex(m.index)
        diff, ci, pv = N7.paired_p(m.to_numpy(), b.to_numpy())
        f_ = g.assign(f=g.pipeline < 0.1).groupby("draw").f.sum().mean(); bf = int((b < 0.1).sum())
        tests.append(dict(test=f"N={n}", available=True, n=len(m), dice=float(m.mean()), dice_untuned=float(b.mean()),
                          diff=diff, ci95=ci, p_one_sided=pv, fail01=float(f_), fail01_untuned=bf,
                          route2=bool(f_ <= 0.8 * bf and diff >= -0.005)))
    av = [t_ for t_ in tests if t_["available"]]
    if av:
        ok = N7.holm(np.array([t_["p_one_sided"] for t_ in av]))
        for t_, o in zip(av, ok):
            t_["route1_holm"] = bool(o); t_["passes"] = bool(o or t_["route2"])
    claims = dict(B=dict(tests=tests, holds=any(t_.get("passes", False) for t_ in tests)),
                  inhospital_reference={h: float(df[(df.hospital == h) & (df.N.astype(str) == "0")].inhospital.mean())
                                        for h in FT_HOSPITALS})
    (out / "claims.json").write_text(json.dumps(claims, indent=1))
    pd.set_option("display.width", 200)
    print("\nmean over the evaluation half (per-patient mean over draws); N = adaptation patients, 0 = no fine-tuning:")
    print(summ.round(4).to_string())
    print("\nclaims:", json.dumps(claims, indent=1))
    print(f"-> {out}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", choices=["finetune", "matched_split", "evaluate"], required=True)
    ap.add_argument("--hospitals", default=",".join(FT_HOSPITALS))
    ap.add_argument("--cache_root", default="~/data")
    ap.add_argument("--splits", default=str(ROOT / "configs" / "splits_lohodev.csv"))
    ap.add_argument("--matched_splits", default=str(ROOT / "configs" / "splits_matched.csv"))
    ap.add_argument("--lohodev", default=str(ROOT / "outputs" / "lohodev"))
    ap.add_argument("--s7a", default=str(ROOT / "outputs" / "s7a_newhospital_jury"))
    ap.add_argument("--s3k", default=str(ROOT / "outputs" / "s3k_radiomics"))
    ap.add_argument("--s5p", default=str(ROOT / "outputs" / "s5p_loho_pipeline"))
    ap.add_argument("--matched_out", default=str(ROOT / "outputs" / "s7b_matched" / "seg_matched_ISPY2"))
    ap.add_argument("--config", default=str(ROOT / "configs" / "s3i_subset_jury.json"))
    ap.add_argument("--out", default=str(ROOT / "outputs" / "s7b_segmenter_adapt"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--smoke", action="store_true", help="20 steps, N=5, 1 draw, 3 evaluation patients (use another --out)")
    a = ap.parse_args(argv)
    out = Path(a.out).expanduser(); out.mkdir(parents=True, exist_ok=True)
    if not (out / "segmenter_adapt_rule.json").exists():
        (out / "segmenter_adapt_rule.json").write_text(json.dumps(RULE, indent=1))   # frozen before any fit
    dict(finetune=step_finetune, matched_split=step_matched_split, evaluate=step_evaluate)[a.step](a, out)


if __name__ == "__main__":
    main()

"""SC-SAM: Specialist-Conditioned SAM for the one-click review (learned fusion of SegResNet and SAM-Med3D).

Model: cids/models/scsam.py (SpecPrompt dense prompt + reliability gate + full-resolution FusionHead on top of
the S2b LoRA SAM-Med3D-turbo). Every learned part starts as an exact no-op, so epoch 0 = plain one-click SAM
(the S2b decoder it is initialised from). Development data only; the test split is refused.

Steps
  --step cache    CPU. Writes decision_rule.json (frozen before any training), then for every train / val patient
                  the specialist's probability in each cached SAM crop: SegResNet OUT-OF-FOLD maps (S3g) for
                  train, the S3f maps for val, resampled to 1.5 mm and cut with the S0 crop origins
                  -> <out>/spec/<cid>.npz (spec uint8 (K,128,128,128))
  --step train    GPU. --fold k (train = the S2b fold-k training patients, init = S2b fold-k decoder) or
                  --fold full (all 1,080, init = sam_s2b_best.pt). Clicks: random tumour voxel. Specialist
                  augmentation: dropped (zeros) with p 0.15, displaced 8-24 voxels with p 0.10. Patients whose
                  automatic or nearest-blob result failed (S3v deep click, Dice < 0.5; training labels only) are
                  sampled 3x as often. Loss: BCE + soft Dice on the crop + 0.2 x BCE(gate, specialist Dice >= 0.5).
                  Val every 5 epochs incl. epoch 0 (= the start model, kept unless an epoch beats it).
  --step eval     GPU. The S3v clicks (deep + offset) on every train (fold model that never saw the patient) and
                  val patient (full model); mask = component at the click, as for S / F_max -> detail.csv
  --step analyse  CPU. Frozen rules with the S3z masks of the same patients and clicks:
                    R10  (primary) the 30 train OOF patients the S3v-OOF agent sends to SAM:
                         mean Dice(SC-SAM) - Dice(F_max = SAM u SegResNet), bootstrap CI lower bound > 0
                    R10b the 108 QC-clicked train patients: SC-SAM as the single tool after the click vs the agent
                         (blob / F_max): mean Dice, bootstrap CI lower bound > 0
                    reported: val, offset click, SC-SAM vs SAM alone, gate AUROC, ablations (--variant)
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))

VOX = 128 ** 3
VARIANTS = dict(full=dict(use_prompt=True, use_fusion=True, use_gate=True, aug=True),
                union=dict(use_prompt=True, use_fusion=True, use_gate=True, aug=True, base_union=True),
                no_prompt=dict(use_prompt=False, use_fusion=True, use_gate=True, aug=True),
                no_fusion=dict(use_prompt=True, use_fusion=False, use_gate=True, aug=True),
                no_gate=dict(use_prompt=True, use_fusion=True, use_gate=False, aug=True),
                no_aug=dict(use_prompt=True, use_fusion=True, use_gate=True, aug=False))
CFG = dict(epochs=30, batch=4, lr_head=3e-4, lr_lora=1e-4, wd=1e-4, warmup_epochs=1, val_every=5,
           p_drop=0.15, p_shift=0.10, shift=(8, 24), hard_weight=3, gate_w=0.2, seed=42)
RULE = dict(
    model="SC-SAM: S2b LoRA SAM-Med3D-turbo + SpecPrompt (dense prompt from the specialist) + reliability gate "
          "+ full-resolution FusionHead; all learned parts start as an exact no-op (epoch 0 = one-click SAM)",
    specialist="SegResNet OUT-OF-FOLD probability (S3g) for train patients; S3f maps for val",
    folds="S2b folds (S3k outer folds): fold-k model trained without fold-k patients; 'full' model for val",
    training=CFG,
    R10="PRIMARY: the 30 train OOF patients the S3v-OOF agent sends to SAM (choices_train_oof_deep tool2 == S): "
        "mean Dice(SC-SAM) - Dice(F_max), patient bootstrap 95% CI lower bound > 0",
    R10b="108 QC-clicked train OOF patients (10% QC budget): SC-SAM as the single tool after the click vs the agent "
         "(nearest blob / F_max): mean Dice, CI lower bound > 0",
    reported="val (all clicked + agent-SAM cases), offset click, SC-SAM vs SAM alone, gate AUROC for specialist "
             "Dice >= 0.5, ablation variants no_prompt / no_fusion / no_gate / no_aug",
    bootstrap=dict(n=5000, seed=0), test="refused (needs the guide's approval and a separate frozen plan)")
RULE_V2 = dict(
    attempt="SECOND attempt, written after v1 (variant 'full') failed R10/R10b (-0.089 on the 30 cases); "
            "both attempts are reported",
    change="variant 'union': the FusionHead residual is added to the union F_max = max(P_sam, P_spec) instead of "
           "to the SAM logit, so epoch 0 = the confirmed rescue mask; everything else as v1 (same data, folds, "
           "augmentation, hard oversampling, epochs); evaluated at 1 mm as union(S3z F_max) + the learned correction "
           "(epoch 0 reproduces F_max exactly; checked with --ckpt start); best epoch chosen on val by the mean of "
           "crop Dice with the real and with a displaced specialist map (specialist failure), start model as fallback",
    R11="PRIMARY (v2): the same 30 train OOF patients: mean Dice(SC-SAM v2) - Dice(F_max), CI lower bound > 0",
    R11b="the 108 QC-clicked train patients: SC-SAM v2 alone vs the agent (blob / F_max), CI lower bound > 0")


# --------------------------------------------------------------------------------------------- cache
def spec_crops(p1: np.ndarray, shape15, origins) -> np.ndarray:
    """Specialist probability (1 mm, float [0,1]) -> uint8 crops (K,128,128,128) at the S0 crop origins (1.5 mm)."""
    import torch
    import torch.nn.functional as F
    from cids.data.cache import crop_pad
    v = F.interpolate(torch.from_numpy(p1.astype(np.float32))[None, None], size=tuple(int(s) for s in shape15),
                      mode="trilinear", align_corners=False)[0, 0].numpy()
    out = []
    for o in origins:
        c, org = crop_pad(v, np.asarray(o) + 64)
        assert np.array_equal(org, o)
        out.append(np.clip(np.round(c * 255), 0, 255).astype(np.uint8))
    return np.stack(out)


def _cache_one(job):
    import torch
    torch.set_num_threads(1)
    cid, emb_path, case_path, out_path = job
    if Path(out_path).exists():
        return cid, "exists"
    d = np.load(emb_path)
    p1 = np.load(case_path)["seg"].astype(np.float32) / 255.0
    np.savez_compressed(out_path, spec=spec_crops(p1, d["shape15"], d["origin"]))
    return cid, "ok"


def items(a, split, col):
    from cids.provenance import require_paths
    sp = pd.read_csv(a.splits)
    rows = sp[sp[col] == split]
    sub = lambda off: "train" if off == "train" else "test"
    lst = [(c, Path(a.emb_root).expanduser() / sub(o) / f"{c}.npz") for c, o in zip(rows.cache_id, rows.official)]
    return require_paths(lst, split, "SAM embeddings")


def cases_dir(d):
    d = Path(d).expanduser()
    return d if any(d.glob("*.npz")) else next(d.rglob("*.npz")).parent


def step_cache(a, out):
    from multiprocessing import Pool
    (out / "decision_rule.json").write_text(json.dumps(RULE, indent=1))        # frozen before any training
    (out / "spec").mkdir(exist_ok=True)
    jobs = []
    for split, cdir in (("train", a.train_cases), ("val", a.val_cases)):
        cd = cases_dir(cdir)
        for cid, ep in items(a, split, "split"):
            cp = cd / f"{cid}.npz"
            if not cp.exists():
                raise SystemExit(f"{split} {cid}: no specialist map in {cd}")
            jobs.append((cid, str(ep), str(cp), str(out / "spec" / f"{cid}.npz")))
    if a.limit:
        jobs = jobs[:a.limit]
    t0 = time.time()
    with Pool(a.workers) as pool:
        for i, (cid, st) in enumerate(pool.imap_unordered(_cache_one, jobs)):
            if (i + 1) % 100 == 0 or i + 1 == len(jobs):
                print(f"  {i + 1}/{len(jobs)} | {(time.time() - t0) / 60:.1f} min", flush=True)
    print(f"CACHE DONE -> {out / 'spec'}  (rule frozen: {out / 'decision_rule.json'})")


# --------------------------------------------------------------------------------------------- model
def build(a, init_ckpt, variant, dev):
    import torch
    from cids.models.sam_lora import BoxCorners, add_lora
    from cids.models.sam_med3d import load_sam_med3d
    from cids.models.scsam import SCSAM
    sam = load_sam_med3d(None if a.random_weights else a.turbo_ckpt, dev)
    keep_encoder = a.step == "eval"
    if not keep_encoder:
        sam.image_encoder = torch.nn.Identity()
    for p in sam.parameters():
        p.requires_grad_(False)
    box = BoxCorners(sam.prompt_encoder)
    add_lora(sam.mask_decoder, ("q_proj", "v_proj"), 8, 16.0)
    if init_ckpt and not a.random_weights:
        st = torch.load(init_ckpt, map_location="cpu", weights_only=False)
        sam.mask_decoder.load_state_dict(st["mask_decoder"]); box.load_state_dict(st["box"])
        if "head" in st:
            fl = st["head"].get("flags", {})
            m = SCSAM(sam, box, base_union=fl.get("base_union", False)); m.load_head_state(st["head"])
            return m.to(dev)
    v = VARIANTS[variant]
    m = SCSAM(sam, box, v["use_prompt"], v["use_fusion"], v["use_gate"], v.get("base_union", False))
    return m.to(dev)


# --------------------------------------------------------------------------------------------- train
def load_case(emb_path, spec_path, first_only=False):
    d, s = np.load(emb_path), np.load(spec_path)["spec"]
    emb, lab = d["emb_post1"], d["label"]
    if first_only:
        emb, lab, s = emb[:1], lab[:1], s[:1]
    return dict(emb=emb.astype(np.float16), bits=np.packbits(lab.reshape(len(lab), -1) > 0, axis=1), spec=s)


def unpack(bits):
    import torch
    return torch.from_numpy(np.unpackbits(np.stack(bits), axis=1, count=VOX).reshape(-1, 128, 128, 128).astype(bool))


def hard_set(path):
    if not path:
        return set()
    oc = pd.read_csv(Path(path).expanduser())
    d = oc[(oc.split == "train_oof") & (oc.click == "deep")]
    return set(d.cache_id[(d.Cn_dice < 0.5) | (d.B_dice < 0.5)])


def augment_spec(spec, rng):
    """Specialist augmentation (B,128,128,128): dropped (zeros) or displaced, per sample."""
    import torch
    out = spec.clone()
    for b in range(len(out)):
        u = rng.random()
        if u < CFG["p_drop"]:
            out[b] = 0
        elif u < CFG["p_drop"] + CFG["p_shift"]:
            sh = [rng.randint(*CFG["shift"]) * rng.choice((-1, 1)) for _ in range(3)]
            out[b] = torch.roll(out[b], shifts=sh, dims=(0, 1, 2))
    return out


def first_click(gt, gen):
    import torch
    from cids.models.sam_lora import sample_clicks
    c, _ = sample_clicks(torch.zeros_like(gt), gt, gen)
    return c


def deep_click(gt_np):
    from scipy import ndimage
    if not gt_np.any():
        return np.array([64, 64, 64])
    dt = ndimage.distance_transform_edt(gt_np)
    return np.array(np.unravel_index(int(dt.argmax()), dt.shape))


def seg_loss(logits, gt):
    import torch
    import torch.nn.functional as F
    x, g = logits[:, 0].float(), gt.float()
    bce = F.binary_cross_entropy_with_logits(x, g)
    p = torch.sigmoid(x).flatten(1); g = g.flatten(1)
    return bce + (1 - (2 * (p * g).sum(1) + 1) / (p.sum(1) + g.sum(1) + 1)).mean()


def dice_np(a, b):
    s = a.sum() + b.sum()
    return 1.0 if s == 0 else 2.0 * (a & b).sum() / s


def degrade(spec):
    """Deterministic 'specialist failed' version of a val crop: the map displaced by 16 voxels on every axis."""
    import torch
    return torch.roll(spec, shifts=(16, 16, 16), dims=(1, 2, 3))


def validate(model, data, dev, amp, batch=4):
    """Val crops 0 (tumour-centred), deterministic deep click -> crop-level Dice of SC-SAM, SAM alone, F_max,
    with the real specialist map and with a displaced one (specialist failure); score = mean of the two SC Dice."""
    import torch
    model.eval()
    res = {"sc": [], "sam": [], "fmax": [], "gate": [], "sc_deg": [], "fmax_deg": []}
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=amp):
        for s in range(0, len(data), batch):
            ch = data[s:s + batch]
            gt = unpack([c["bits"][0] for c in ch])
            emb = torch.from_numpy(np.stack([c["emb"][0] for c in ch])).to(dev).float()
            spec = torch.from_numpy(np.stack([c["spec"][0] for c in ch])).to(dev).float() / 255
            co = torch.tensor(np.stack([deep_click(g.numpy()) for g in gt])[:, None], dtype=torch.float32, device=dev)
            lg, g = model(emb, co, spec)
            flags = (model.use_prompt, model.use_fusion)
            model.use_prompt, model.use_fusion = False, False
            sam_lg, _ = model(emb, co, spec)
            model.use_prompt, model.use_fusion = flags
            psam = torch.sigmoid(sam_lg[:, 0].float())
            sdeg = degrade(spec)
            lg_d, _ = model(emb, co, sdeg)
            for b in range(len(ch)):
                res["sc_deg"].append(dice_np(lg_d[b, 0].float().cpu().numpy() > 0, gt[b].numpy()))
                res["fmax_deg"].append(dice_np(torch.maximum(psam[b], sdeg[b]).cpu().numpy() > 0.5, gt[b].numpy()))
                gb = gt[b].numpy()
                res["sc"].append(dice_np(lg[b, 0].float().cpu().numpy() > 0, gb))
                res["sam"].append(dice_np(psam[b].cpu().numpy() > 0.5, gb))
                res["fmax"].append(dice_np(torch.maximum(psam[b], spec[b]).cpu().numpy() > 0.5, gb))
                res["gate"].append(float(g[b]))
    model.train()
    m = {k: float(np.mean(v)) for k, v in res.items()}
    m["score"] = (m["sc"] + m["sc_deg"]) / 2
    return m


def step_train(a, out):
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    amp = dev == "cuda"
    random.seed(CFG["seed"]); np.random.seed(CFG["seed"]); torch.manual_seed(CFG["seed"])
    gen = torch.Generator(device=dev).manual_seed(CFG["seed"])
    col = "split" if a.fold == "full" else f"s2b_f{a.fold}"
    run = out / f"{a.variant}_f{a.fold}"
    run.mkdir(parents=True, exist_ok=True)
    if a.variant == "union" and not (out / "decision_rule_union.json").exists():
        (out / "decision_rule_union.json").write_text(json.dumps(RULE_V2, indent=1))   # frozen before v2 training
    spec_dir = out / "spec"
    tr, va = items(a, "train", col), items(a, "val", col)
    if a.limit:
        tr, va = tr[:a.limit], va[:max(2, a.limit // 4)]
    print(f"SC-SAM train | variant {a.variant} | fold {a.fold} ({col}) | train {len(tr)} | val {len(va)} | {dev}")
    tdata = [dict(cid=c, **load_case(p, spec_dir / f"{c}.npz")) for c, p in tr]
    vdata = [dict(cid=c, **load_case(p, spec_dir / f"{c}.npz", True)) for c, p in va]
    hard = hard_set(a.hard_from)
    weights = np.array([CFG["hard_weight"] if d["cid"] in hard else 1 for d in tdata], float)
    print(f"hard patients oversampled: {int((weights > 1).sum())} of {len(tdata)}")
    model = build(a, a.init_ckpt, a.variant, dev)
    lora = [p for n, p in model.sam.named_parameters() if n.endswith((".A", ".B"))]
    for p in lora:
        p.requires_grad_(True)
    head = list(model.prompt.parameters()) + list(model.fusion.parameters())
    opt = torch.optim.AdamW([dict(params=head, lr=CFG["lr_head"]), dict(params=lora, lr=CFG["lr_lora"])],
                            weight_decay=CFG["wd"])
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    nb = max(1, len(tdata) // CFG["batch"])
    total, warm = nb * a.epochs, nb * CFG["warmup_epochs"]
    base = [g["lr"] for g in opt.param_groups]

    def save(path):
        torch.save(dict(mask_decoder=model.sam.mask_decoder.state_dict(), box=model.box_mod.state_dict(),
                        head=model.head_state()), path)

    m0 = validate(model, vdata, dev, amp)                          # epoch 0 = the start model (no-op heads)
    best, log = m0["score"], [dict(epoch=0, **m0)]
    save(run / "best.pt"); save(run / "start.pt")
    print("epoch 0 (start model): " + " ".join(f"{k} {v:.4f}" for k, v in m0.items()), flush=True)
    rng, step = random.Random(CFG["seed"]), 0
    model.train()
    for ep in range(1, a.epochs + 1):
        order = rng.choices(range(len(tdata)), weights=weights, k=nb * CFG["batch"])
        losses = []
        for b in range(nb):
            for g, lr0 in zip(opt.param_groups, base):
                g["lr"] = lr0 * (step / max(1, warm) if step < warm else
                                 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm))))
            idx = order[b * CFG["batch"]:(b + 1) * CFG["batch"]]
            ks = [rng.randrange(len(tdata[i]["emb"])) for i in idx]
            gt = unpack([tdata[i]["bits"][k] for i, k in zip(idx, ks)]).to(dev)
            emb = torch.from_numpy(np.stack([tdata[i]["emb"][k] for i, k in zip(idx, ks)])).to(dev).float()
            spec = torch.from_numpy(np.stack([tdata[i]["spec"][k] for i, k in zip(idx, ks)])).to(dev).float() / 255
            if VARIANTS[a.variant]["aug"]:
                spec = augment_spec(spec, rng)
            ok = gt.flatten(1).any(1)
            if not ok.any():
                continue
            gt, emb, spec = gt[ok], emb[ok], spec[ok]
            co = first_click(gt, gen)
            y_g = torch.tensor([dice_np((s > 0.5).cpu().numpy(), g.cpu().numpy()) >= 0.5 for s, g in zip(spec, gt)],
                               dtype=torch.float32, device=dev)
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                lg, gate = model(emb, co, spec)
                loss = seg_loss(lg, gt)
            loss = loss + CFG["gate_w"] * torch.nn.functional.binary_cross_entropy(gate.float().clamp(1e-4, 1 - 1e-4), y_g)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            losses.append(loss.item()); step += 1
        line = f"epoch {ep}: loss {np.mean(losses):.4f}"
        if ep % CFG["val_every"] == 0 or ep == a.epochs:
            m = validate(model, vdata, dev, amp)
            log.append(dict(epoch=ep, loss=float(np.mean(losses)), **m))
            if m["score"] > best:
                best = m["score"]; save(run / "best.pt")
            line += " | val " + " ".join(f"{k} {v:.4f}" for k, v in m.items()) + f" | best {best:.4f}"
        print(line, flush=True)
    pd.DataFrame(log).to_csv(run / "log.csv", index=False)
    print(f"TRAIN DONE -> {run / 'best.pt'}")


# --------------------------------------------------------------------------------------------- eval
def predict(model, img, p_seg, p, dev, amp):
    """One click p (1 mm) -> SC-SAM probability at 1 mm + gate (crop exactly as S3u/S3v sam_one_click)."""
    import torch
    import torch.nn.functional as F
    import s3a_seg2sam as s3
    import s3m_contour_study as M
    img15, _ = s3.resample(img, np.zeros(img.shape[1:], np.uint8))
    shape15 = img15.shape[1:]
    c15 = np.clip(M.to_crop(p, np.zeros(3, int)), 0, np.asarray(shape15) - 1)
    post, fg = img15[1], (img15[1] > 0).astype(np.uint8)
    vc, origin = s3.crop_pad(post, c15)
    fc, _ = s3.crop_pad(fg, c15)
    crop = s3.znorm(vc, fc)
    pc = np.clip(c15 - origin, 0, s3.SAM_SIZE - 1)
    ps15 = F.interpolate(torch.from_numpy(p_seg.astype(np.float32))[None, None], size=tuple(shape15),
                         mode="trilinear", align_corners=False)[0, 0].numpy()
    sc, _ = s3.crop_pad(ps15, c15)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=amp):
        x = torch.from_numpy(np.ascontiguousarray(crop[None, None])).float().to(dev)
        emb = model.sam.image_encoder(x).float()
        co = torch.tensor(np.asarray([pc], np.float32)[:, None], device=dev)
        spec = torch.from_numpy(np.ascontiguousarray(sc[None])).float().to(dev)
        out = model.parts(emb, co, spec)
        g = float(out["gate"][0])
        if out["residual"] is None:
            prob = torch.sigmoid(out["final"][0, 0].float()).cpu().numpy()
            return M.paste_back(prob, origin, shape15, img.shape[1:]), g
        psam = torch.sigmoid(out["sam"][0].float()).cpu().numpy()
        res = out["residual"][0].float().cpu().numpy()
    # union variant: the union itself at 1 mm exactly as S3z F_max (SAM pasted back, max with the 1 mm specialist
    # map), plus the learned correction pasted back from the crop (0 outside the crop) -> epoch 0 == F_max
    base = np.maximum(M.paste_back(psam, origin, shape15, img.shape[1:]), p_seg)
    corr = M.paste_back(res, origin, shape15, img.shape[1:])
    b = np.clip(base, 1e-3, 1 - 1e-3)
    return 1 / (1 + np.exp(-(np.log(b) - np.log1p(-b) + corr))), g


def step_eval(a, out):
    import torch
    import s3m_contour_study as M
    import s3u_click_biomarkers as U
    from cids.data.cache import find_cache_root, load_case as load_img
    from cids.provenance import require_cases
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    amp = dev == "cuda"
    oc = pd.read_csv(Path(a.s3v_out).expanduser() / "outcomes.csv")
    if not oc[oc.split == "train_oof"].sam_decoder.astype(str).str.startswith("fold").all():
        raise SystemExit("--s3v_out must be the OUT-OF-FOLD S3v run")
    fold_of = dict(pd.read_csv(Path(a.folds).expanduser()).values)
    root = find_cache_root(str(Path(a.cache_root).expanduser()) if a.cache_root else "")
    sp = pd.read_csv(a.splits)
    paths, cdirs = {}, {}
    for split, cs, cdir in (("train_oof", "train", a.train_cases), ("val", "val", a.val_cases)):
        d = cases_dir(cdir)
        for cid, path in require_cases(sp, root, cs):
            paths[(split, cid)], cdirs[(split, cid)] = path, d
    runs = {}
    for k in sorted(set(fold_of.values())) + ["full"]:
        ck = out / f"{a.variant}_f{k}" / f"{a.ckpt}.pt"
        if not a.random_weights and not ck.exists():
            raise SystemExit(f"missing {ck}: train fold {k} first")
        runs[k] = build(a, str(ck), a.variant, dev).eval()
    pats = oc[["split", "cache_id"]].drop_duplicates().values.tolist()
    if a.limit:
        pats = [x for s in ("train_oof", "val") for x in [q for q in pats if q[0] == s][:a.limit]]
    det = out / (f"detail_{a.variant}.csv" if a.ckpt == "best" else f"detail_{a.variant}_{a.ckpt}.csv")
    part = det.with_suffix(".partial.csv")
    rows = pd.read_csv(part).to_dict("records") if part.exists() else []
    done = {(r["split"], r["cache_id"]) for r in rows}
    todo = [q for q in pats if tuple(q) not in done]
    print(f"SC-SAM eval | variant {a.variant} | {len(pats)} patients ({len(pats) - len(todo)} done)", flush=True)
    t0 = time.time()
    for i, (split, cid) in enumerate(todo):
        img, gt = load_img(paths[(split, cid)])
        gt = gt > 0
        p_seg = np.load(cdirs[(split, cid)] / f"{cid}.npz")["seg"].astype(np.float32) / 255.0
        model = runs[fold_of[cid]] if split == "train_oof" else runs["full"]
        for _, r in oc[(oc.split == split) & (oc.cache_id == cid)].iterrows():
            p = tuple(int(v) for v in json.loads(r.click_xyz))
            prob, g = predict(model, img, p_seg, p, dev, amp)
            m = U.component_at(prob > 0.5, p)
            rows.append(dict(split=split, cache_id=cid, click=r.click, SC_dice=M.dice_count(m, gt),
                             SC_ml=float(m.sum()) / 1000, gate=g))
        if (i + 1) % 100 == 0 or i + 1 == len(todo):
            pd.DataFrame(rows).to_csv(part, index=False)
            print(f"  {i + 1}/{len(todo)} | {(time.time() - t0) / 60:.1f} min", flush=True)
    pd.DataFrame(rows).to_csv(det, index=False)
    if part.exists():
        part.unlink()
    print(f"EVAL DONE -> {det}")


# --------------------------------------------------------------------------------------------- analyse
def boot(x, n=5000, seed=0):
    x = np.asarray(x, float)
    if len(x) < 2:
        return [float("nan")] * 2
    rng = np.random.default_rng(seed)
    v = np.array([x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)])
    return [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))]


def auroc(y, s):
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y)
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else float("nan")


def step_analyse(a, out):
    import s3v_review_agent as V
    det = pd.read_csv(out / f"detail_{a.variant}.csv")
    z = Path(a.s3z_out).expanduser()
    res, rows = {}, []
    for split in ("train_oof", "val"):
        for click in ("deep", "offset"):
            ch = pd.read_csv(z / f"choices_{split}_{click}.csv")
            d = ch.merge(det[(det.split == split) & (det.click == click)][["cache_id", "SC_dice", "gate"]],
                         on="cache_id", how="inner", validate="one_to_one").sort_values("cache_id")
            if len(d) != len(ch):
                raise SystemExit(f"{split} {click}: SC-SAM detail does not cover every patient")
            d = d.reset_index(drop=True)
            sel = V.select(d.qc.to_numpy(), d.cache_id.to_numpy(), 0.10)
            agent = np.where(d.tool2 == "S", d.FM_dice, d.Cn_dice)
            sam_cases = (d.tool2 == "S").to_numpy()
            r = dict(split=split, click=click, n=len(d), n_clicked=int(sel.sum()), n_agent_sam=int(sam_cases.sum()))
            for name, m in (("agent_sam_cases", sam_cases), ("qc_clicked", sel), ("all", np.ones(len(d), bool))):
                for t in ("Cn", "S", "FM", "SC"):
                    r[f"{name}_{t}"] = float(d[f"{t}_dice"][m].mean()) if m.any() else np.nan
                r[f"{name}_agent"] = float(agent[m].mean()) if m.any() else np.nan
            r["gate_auroc_blob_ok"] = auroc((d.Cn_dice >= 0.5).astype(int), d.gate)
            rows.append(r)
            if click == "deep":
                dsc = (d.SC_dice - d.FM_dice)[sam_cases].to_numpy()
                dsel = (d.SC_dice.to_numpy() - agent)[sel]
                res[split] = dict(
                    R10=dict(n=int(sam_cases.sum()), SC=float(d.SC_dice[sam_cases].mean()) if sam_cases.any() else None,
                             F_max=float(d.FM_dice[sam_cases].mean()) if sam_cases.any() else None,
                             diff=float(dsc.mean()) if len(dsc) else None, ci95=boot(dsc),
                             better=int((dsc > 1e-9).sum()), worse=int((dsc < -1e-9).sum()),
                             passes=bool(len(dsc) > 1 and boot(dsc)[0] > 0)),
                    R10b=dict(n=int(sel.sum()), SC=float(d.SC_dice[sel].mean()), agent=float(agent[sel].mean()),
                              diff=float(dsel.mean()), ci95=boot(dsel), better=int((dsel > 1e-9).sum()),
                              worse=int((dsel < -1e-9).sum()), passes=bool(boot(dsel)[0] > 0)))
    t = pd.DataFrame(rows)
    t.to_csv(out / f"summary_{a.variant}.csv", index=False)
    st = out / f"detail_{a.variant}_start.csv"
    if a.variant == "union" and st.exists():                     # parity: untrained v2 must reproduce F_max
        s0 = pd.read_csv(st)
        z0 = pd.read_csv(z / "choices_train_oof_deep.csv")[["cache_id", "FM_dice"]]
        m0 = s0[(s0.split == "train_oof") & (s0.click == "deep")].merge(z0, on="cache_id")
        diff = (m0.SC_dice - m0.FM_dice).abs()
        res["parity_start_vs_Fmax"] = dict(n=len(m0), mean_abs=float(diff.mean()), max_abs=float(diff.max()))
        print(f"PARITY start model vs F_max (train deep): mean |diff| {diff.mean():.5f}, max {diff.max():.4f}")
    verdict = dict(variant=a.variant, rule_names="R11 / R11b (second attempt)" if a.variant == "union" else "R10 / R10b",
                   R10_primary=res["train_oof"]["R10"]["passes"],
                   R10b=res["train_oof"]["R10b"]["passes"], rules=res)
    (out / f"rules_{a.variant}.json").write_text(json.dumps(verdict, indent=1, default=float))
    pd.set_option("display.width", 250)
    print(t.round(4).T.to_string())
    print("\nRULES:", json.dumps(verdict, indent=1, default=float))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", choices=["cache", "train", "eval", "analyse"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--splits", default=str(ROOT / "configs" / "splits.csv"),
                    help="cache/eval: configs/splits.csv; train: the S2b folds splits (columns s2b_f<k>)")
    ap.add_argument("--emb_root", default="")
    ap.add_argument("--train_cases", default="", help="S3g OOF maps (seg, lab)")
    ap.add_argument("--val_cases", default="", help="S3f val maps (seg, lab)")
    ap.add_argument("--cache_root", default="")
    ap.add_argument("--turbo_ckpt", default="")
    ap.add_argument("--init_ckpt", default="", help="train: S2b fold decoder (full: sam_s2b_best.pt)")
    ap.add_argument("--fold", default="full")
    ap.add_argument("--variant", choices=sorted(VARIANTS), default="full")
    ap.add_argument("--epochs", type=int, default=CFG["epochs"])
    ap.add_argument("--ckpt", choices=["best", "start"], default="best",
                    help="eval: best.pt, or start.pt (the untrained start model = parity check)")
    ap.add_argument("--hard_from", default="", help="S3v-OOF outcomes.csv (hard-patient oversampling)")
    ap.add_argument("--s3v_out", default="")
    ap.add_argument("--s3z_out", default="")
    ap.add_argument("--folds", default="", help="S3k folds.csv")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--random_weights", action="store_true", help="tests only")
    a = ap.parse_args()
    for f in (a.train_cases, a.val_cases, a.s3v_out, a.s3z_out):
        if f and "test" in Path(f).name.lower():
            raise SystemExit("SC-SAM development: test files are refused")
    out = Path(a.out).expanduser(); out.mkdir(parents=True, exist_ok=True)
    if a.step != "cache" and not (out / "decision_rule.json").exists():
        raise SystemExit("run --step cache first (it freezes the rules)")
    if a.step in ("train", "eval") and not a.random_weights and not a.turbo_ckpt:
        raise SystemExit("--turbo_ckpt is required")
    dict(cache=step_cache, train=step_train, eval=step_eval, analyse=step_analyse)[a.step](a, out)


if __name__ == "__main__":
    main()

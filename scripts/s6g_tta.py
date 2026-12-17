"""S6g (E1b-B): 8-flip test-time augmentation (TTA) uncertainty of the automatic tumour size. GPU, development only.

For every development patient the SegResNet that produced its candidates is re-run on the 8 flips of the scan
(identity + every combination of the three axis flips), each prediction flipped back:
    train OOF patients: the fold model that never saw the patient (seg_oof/fold<k>/seg_fold<k>/best.pt; the fold is
                        the folder whose heldout_pred/ holds the patient)
    val patients:       --val_ckpt (the SegResNet whose candidates S3f/S3k used for validation)
Per patient, restricted to the AUTOMATIC mask's region (kept blobs of S3k B0_rad, dilated 5 mm):
    tta_d3_std / tta_d3_range   spread of the 3D longest diameter of the flip masks (P > 0.5 inside the region,
                                largest component), mm
    tta_dax_std                 the same for the best axial-slice diameter
    tta_entropy                 mean binary entropy of the flip-averaged probability inside the region
    tta_pair_dice               mean pairwise Dice of the 8 flip masks inside the region (1 = stable)
    tta_largest_off             share of flips whose largest component in the WHOLE volume misses the automatic
                                mask (candidate-rank instability)
Test split: never read.

Steps (vlm or cids env with MONAI + torch)
    --step time   10 patients (5 train, 5 val), prints seconds per scan and the projection for 1,200: run first
    --step run    all development patients, resumable (one row per patient appended to tta_features.csv)
Example
    python -u scripts/s6g_tta.py --step time --cache_root ~/data --oof_root ~/CIDS/outputs/seg_oof \\
        --val_ckpt <path to the validation SegResNet best.pt> --gpu 1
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

FLIPS = [tuple(ax for ax, b in zip((1, 2, 3), bits) if b) for bits in
         [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (1, 0, 1), (0, 1, 1), (1, 1, 1)]]
DILATE_MM = 5


def fold_of_train(oof_root):
    """cid -> checkpoint path, from the fold folders' heldout_pred/ (or heldout_pred.zip) listings."""
    import zipfile
    m = {}
    for d in sorted(Path(oof_root).expanduser().glob("fold*/seg_fold*")):
        ck = d / "best.pt"
        if not ck.exists():
            continue
        hp = d / "heldout_pred"
        names = [p.stem for p in hp.glob("*.npz")] if hp.exists() else \
            [Path(n).stem for n in zipfile.ZipFile(d / "heldout_pred.zip").namelist() if n.endswith(".npz")] \
            if (d / "heldout_pred.zip").exists() else []
        for c in names:
            if c in m:
                raise SystemExit(f"{c} is held out by two folds")
            m[c] = ck
    return m


def load_model(ckpt, dev):
    import torch
    from cids.models.segresnet_text import TextSegResNet
    model = TextSegResNet(text=False).to(dev)
    st = torch.load(ckpt, map_location=dev, weights_only=False)
    model.load_state_dict(st["model"] if isinstance(st, dict) and "model" in st else st)
    return model.eval()


def flip_probs(model, img2, dev, patch=96, overlap=0.5):
    """8 probability maps (flipped back), each on the cache grid."""
    import torch
    from monai.inferers import sliding_window_inference
    from cids.data.volumes import pad_to, three_channel, unpad
    img, pads = pad_to(three_channel(img2), (patch,) * 3)
    x = torch.from_numpy(img)[None].to(dev)
    out = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for f in FLIPS:
            xf = torch.flip(x, dims=[d + 1 for d in f]) if f else x
            lg = sliding_window_inference(xf, (patch,) * 3, sw_batch_size=4, predictor=model, overlap=overlap,
                                          mode="gaussian")
            p = torch.sigmoid(lg.float())
            p = torch.flip(p, dims=[d + 1 for d in f]) if f else p
            out.append(unpad(p[0, 0].cpu().numpy(), pads))
    return out


def features(probs, auto):
    import s5a_answers as A
    import s6b_caliper_realism as C
    from scipy import ndimage
    if not auto.any():
        return dict(tta_d3_std=np.nan, tta_d3_range=np.nan, tta_dax_std=np.nan, tta_entropy=np.nan,
                    tta_pair_dice=np.nan, tta_largest_off=np.nan)
    region = ndimage.binary_dilation(auto, iterations=DILATE_MM)
    d3, dax, masks, off = [], [], [], 0
    for p in probs:
        m = (p > 0.5) & region
        comps = A.components(m, min_vox=1)
        if comps:
            d3.append(A.feret_diameter(comps[0])); dax.append(C.plane_diameters(comps[0], C.AXIAL_AXIS)[0])
        else:
            d3.append(0.0); dax.append(0.0)
        masks.append(m)
        whole = A.components(p > 0.5)
        if not whole or not (whole[0] & auto).any():
            off += 1
    mp = np.mean(probs, axis=0)[region]
    ent = float(np.mean(-(mp * np.log(mp + 1e-6) + (1 - mp) * np.log(1 - mp + 1e-6))))
    pd_ = [A.dice(masks[i], masks[j]) for i in range(len(masks)) for j in range(i + 1, len(masks))]
    return dict(tta_d3_std=float(np.std(d3)), tta_d3_range=float(np.ptp(d3)), tta_dax_std=float(np.std(dax)),
                tta_entropy=ent, tta_pair_dice=float(np.mean(pd_)), tta_largest_off=off / len(probs))


def jobs(a):
    from cids.data.cache import find_cache_root
    from cids.provenance import require_cases
    root = find_cache_root(str(Path(a.cache_root).expanduser()))
    sp = pd.read_csv(a.splits)
    pp = pd.read_csv(Path(a.s3k).expanduser() / "per_patient.csv")
    fold = fold_of_train(a.oof_root)
    out = []
    for split, cs, cdir in (("train_oof", "train", a.train_cases), ("val", "val", a.val_cases)):
        cd = Path(cdir).expanduser()
        cd = cd if any(cd.glob("*.npz")) else next(cd.rglob("*.npz")).parent
        q = pp[pp.split == split].set_index("cache_id")
        for cid, path in require_cases(sp, root, cs):          # development only: test never read
            ck = fold.get(cid) if split == "train_oof" else Path(a.val_ckpt).expanduser()
            if ck is None:
                raise SystemExit(f"{cid}: no out-of-fold checkpoint holds it out (check --oof_root)")
            s = q.loc[cid, "B0_rad_subset"] if cid in q.index else ""
            kept = [] if pd.isna(s) or str(s) == "" else [int(x) for x in str(s).split("+")]
            out.append((cid, split, path, cd / f"{cid}.npz", kept, str(ck)))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", choices=["time", "run"], required=True)
    ap.add_argument("--cache_root", default="~/data")
    ap.add_argument("--splits", default=str(ROOT / "configs" / "splits.csv"))
    ap.add_argument("--s3k", default=str(ROOT / "outputs" / "s3k_radiomics"))
    ap.add_argument("--train_cases", default=str(ROOT / "outputs" / "s3g_oof_masks" / "cases"))
    ap.add_argument("--val_cases", default=str(ROOT / "outputs" / "s3f_jury_masks" / "s3f_jury" / "cases"))
    ap.add_argument("--oof_root", default=str(ROOT / "outputs" / "seg_oof"))
    ap.add_argument("--val_ckpt", required=True)
    ap.add_argument("--overlap", type=float, default=0.5)
    ap.add_argument("--gpu", type=int, default=1)
    ap.add_argument("--out", default=str(ROOT / "outputs" / "s6g_tta"))
    a = ap.parse_args(argv)
    import torch
    from cids.data.cache import load_case
    dev = f"cuda:{a.gpu}"
    torch.cuda.set_device(dev)
    out = Path(a.out).expanduser(); out.mkdir(parents=True, exist_ok=True)
    js = jobs(a)
    if a.step == "time":
        js = [j for j in js if j[1] == "train_oof"][:5] + [j for j in js if j[1] == "val"][:5]
        f = out / "tta_timing.csv"
    else:
        f = out / "tta_features.csv"
        done = set(pd.read_csv(f).cache_id) if f.exists() else set()
        js = [j for j in js if j[0] not in done]
    print(f"S6g {a.step} | {len(js)} patients | {len(FLIPS)} flips | overlap {a.overlap} | {dev}", flush=True)
    models, t_all = {}, time.time()
    for i, (cid, split, path, lab_path, kept, ck) in enumerate(js):
        if ck not in models:
            models.clear(); torch.cuda.empty_cache()
            models[ck] = load_model(ck, dev)
        img2, _ = load_case(path)
        lab = np.load(lab_path)["lab"]
        auto = np.isin(lab, kept) if kept else np.zeros(lab.shape, bool)
        torch.cuda.synchronize(); t0 = time.time()
        probs = flip_probs(models[ck], img2, dev, overlap=a.overlap)
        torch.cuda.synchronize(); t_gpu = time.time() - t0
        t1 = time.time()
        feats = features(probs, auto)
        row = dict(cache_id=cid, split=split, gpu_s=t_gpu, cpu_s=time.time() - t1, shape="x".join(map(str, img2.shape[1:])),
                   **feats)
        pd.DataFrame([row]).to_csv(f, mode="a", header=not f.exists(), index=False)
        if a.step == "time" or (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(js)} {cid}: GPU {t_gpu:.1f} s, CPU {row['cpu_s']:.1f} s | "
                  f"d3 std {feats['tta_d3_std']:.2f} mm | pair Dice {feats['tta_pair_dice']:.3f}", flush=True)
    if a.step == "time":
        t = pd.read_csv(f).tail(len(js))
        per = float((t.gpu_s + t.cpu_s).mean())
        print(json.dumps(dict(seconds_per_scan=per, gpu_s_mean=float(t.gpu_s.mean()), cpu_s_mean=float(t.cpu_s.mean()),
                              projected_hours_1200=per * 1200 / 3600), indent=1))
    print(f"-> {f} ({(time.time() - t_all) / 60:.1f} min)")


if __name__ == "__main__":
    main()

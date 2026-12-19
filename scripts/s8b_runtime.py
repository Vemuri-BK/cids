"""S8b (E9a runtime): how long does one patient take, step by step?

Steps timed on the first --n validation patients (sorted ids; official test never read), after one warm-up patient:
    GPU step (cids env)   load the cached scan, SegResNet sliding-window inference (overlap 0.5, AMP), save the map
    CPU step (vlm env)    candidates + radiomics clues (S5p code), jury decision (S3k recipe; the one-off fit time is
                          reported separately), report numbers (side, components, diameters, volume, size-based T
                          category: S6d describe)
Usage (server)
    source ~/venvs/cids/bin/activate && CUDA_VISIBLE_DEVICES=0 python -u scripts/s8b_runtime.py --step gpu --cache_root ~/data
    source ~/venvs/vlm/bin/activate  && python -u scripts/s8b_runtime.py --step cpu --cache_root ~/data
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))


def val_cases(a):
    from cids.data.cache import find_cache_root
    from cids.provenance import require_cases
    sp = pd.read_csv(a.splits)
    root = find_cache_root(str(Path(a.cache_root).expanduser()))
    return sorted(require_cases(sp, Path(root), "val"))[: a.n + 1]          # +1 warm-up


def step_gpu(a, out):
    import torch
    import s1_train_segresnet as S1
    from cids.data.volumes import VolumeDataset, unpad
    from cids.models.segresnet_text import TextSegResNet
    dev = S1.DEV
    cases = val_cases(a)
    t = time.time()
    model = TextSegResNet(text=False).to(dev)
    model.load_state_dict(torch.load(Path(a.ckpt).expanduser(), map_location=dev, weights_only=False))
    model.eval()
    t_model = time.time() - t
    ds = VolumeDataset(cases, 96)
    (out / "prob").mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(len(cases)):
        t0 = time.time(); item = ds[i]; t1 = time.time()
        prob = unpad(S1.predict_volume(model, item["image"], None, 96, dev == "cuda", 0.5), item["pads"])
        if dev == "cuda":
            torch.cuda.synchronize()
        t2 = time.time()
        np.savez_compressed(out / "prob" / f"{item['cid']}.npz", mask=(prob > 0.5).astype(np.uint8),
                            prob=np.round(prob * 255).astype(np.uint8))
        t3 = time.time()
        rows.append(dict(cache_id=item["cid"], warmup=int(i == 0), load_s=t1 - t0, segment_s=t2 - t1, save_s=t3 - t2,
                         shape="x".join(map(str, prob.shape))))
        print(f"  {item['cid']}: load {t1 - t0:.2f} s | SegResNet {t2 - t1:.2f} s | save {t3 - t2:.2f} s", flush=True)
    pd.DataFrame(rows).to_csv(out / "gpu_times.csv", index=False)
    info = dict(device=dev, gpu=(torch.cuda.get_device_name(0) if dev == "cuda" else "cpu"), model_load_s=t_model,
                params_m=sum(p.numel() for p in model.parameters()) / 1e6,
                peak_gpu_mem_gb=(torch.cuda.max_memory_allocated() / 1e9 if dev == "cuda" else 0.0))
    (out / "gpu_info.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))


def step_cpu(a, out):
    import s3j_selection_tradeoff as J
    import s3k_radiomics_matched as K
    import s5l_feature_groups as L
    import s5p_loho_pipeline as P
    import s6d_synoptic_report as D
    from cids.data.cache import load_case
    C = json.loads(Path(a.config).expanduser().read_text())
    _, FB, _ = L.arms_features(C)
    t = time.time()
    train = J.load_patients(Path(a.s3k).expanduser() / "train_oof_table.csv", FB, C["forbidden_features"])
    arm, model, thr, _ = K.fit_arm("B0_rad", FB, train, C, C["seed"])
    t_fit = time.time() - t
    lr = int(json.loads((Path(a.s5a).expanduser() / "geometry.json").read_text())["lr_axis"])
    tmp = out / "tmp"; tmp.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, (cid, path) in enumerate(val_cases(a)):
        t0 = time.time()
        r, q = P._case((cid, str(path), str(out / "prob" / f"{cid}.npz"), str(tmp / f"{cid}_case.npz")))
        t1 = time.time()
        tab = tmp / f"{cid}_table.csv"
        P.assemble(r, q).to_csv(tab, index=False)
        p = J.load_patients(tab, FB, C["forbidden_features"])[0]
        keep = J.decide_threshold(arm, model, p, thr)
        kept = [int(k) for k in p["k"][keep]] if p["K"] else []
        t2 = time.time()
        img, _ = load_case(path)
        lab = np.load(tmp / f"{cid}_case.npz")["lab"]
        auto = np.isin(lab, kept) if kept else np.zeros(lab.shape, bool)
        rep = D.describe(auto, img[1] > 0, lr)
        t3 = time.time()
        rows.append(dict(cache_id=cid, warmup=int(i == 0), n_candidates=int(p["K"]), candidates_radiomics_s=t1 - t0,
                         jury_s=t2 - t1, report_s=t3 - t2, t_stage=rep["t_stage"], diameter_mm=rep["diameter_mm"]))
        print(f"  {cid}: candidates + radiomics {t1 - t0:.2f} s ({p['K']} blobs) | jury {t2 - t1:.2f} s | "
              f"report numbers {t3 - t2:.2f} s", flush=True)
    cpu = pd.DataFrame(rows); cpu.to_csv(out / "cpu_times.csv", index=False)
    gpu = pd.read_csv(out / "gpu_times.csv")
    d = gpu.merge(cpu, on=["cache_id", "warmup"]); d = d[d.warmup == 0]
    steps = ["load_s", "segment_s", "save_s", "candidates_radiomics_s", "jury_s", "report_s"]
    d["total_s"] = d[steps].sum(axis=1)
    summ = d[steps + ["total_s"]].agg(["mean", "median", "min", "max"]).T.round(2)
    summ.to_csv(out / "runtime_summary.csv")
    gi = json.loads((out / "gpu_info.json").read_text())
    print(f"\nper patient ({len(d)} validation patients, after 1 warm-up; GPU {gi['gpu']}, "
          f"SegResNet {gi['params_m']:.1f} M parameters, peak GPU memory {gi['peak_gpu_mem_gb']:.1f} GB, "
          f"CPU workers 1):")
    print(summ.to_string())
    print(f"one-off: model load {gi['model_load_s']:.1f} s; jury fit on 1,080 training patients {t_fit:.1f} s "
          f"(done once, not per patient)")
    print(f"-> {out}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", choices=["gpu", "cpu"], required=True)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--cache_root", default="~/data")
    ap.add_argument("--splits", default=str(ROOT / "configs" / "splits.csv"))
    ap.add_argument("--ckpt", default=str(ROOT / "checkpoints" / "segresnet_img_e100_best.pt"))
    ap.add_argument("--s3k", default=str(ROOT / "outputs" / "s3k_radiomics"))
    ap.add_argument("--s5a", default=str(ROOT / "outputs" / "s5a_answers"))
    ap.add_argument("--config", default=str(ROOT / "configs" / "s3i_subset_jury.json"))
    ap.add_argument("--out", default=str(ROOT / "outputs" / "s8b_runtime"))
    a = ap.parse_args(argv)
    out = Path(a.out).expanduser(); out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("OMP_NUM_THREADS", "8")
    dict(gpu=step_gpu, cpu=step_cpu)[a.step](a, out)


if __name__ == "__main__":
    main()

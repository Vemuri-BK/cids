"""S16a: convert an external breast DCE-MRI dataset to the CIDS 1 mm cache (no model, no scoring).

The transform is an exact copy of the one that built the MAMA-MIA cache (FADC-main/scripts/preprocess_to_cache.py,
_process_one), so external cases look exactly like MAMA-MIA cases to the frozen pipeline:
    LoadImage -> channel first -> Orientation RAS -> Spacing 1 mm (images bilinear, label nearest)
    -> per-channel percentile scaling 1-99 % to [0, 1] with clipping -> CropForeground on post1
    -> concat [pre, post1] -> SpatialPad to at least (128, 128, 64)
    saved as <out>/<split>/<cache_id>.npz: image (2, X, Y, Z) float16, label (1, X, Y, Z) uint8
Extra arrays (other labels, e.g. the breast mask) go through the same geometry and are saved under their own keys;
cids.data.cache.load_case reads only 'image' and 'label'.

Steps
    parity    rebuild one MAMA-MIA case from its raw NIfTI and compare with its existing cache file (must match)
    verify    Yunnan: md5 of every downloaded zip against the Zenodo record (API), list missing / bad files
    unzip     Yunnan: extract each N.zip into <raw>/unzipped/N/ (skips cases already extracted)
    convert   Yunnan: P0 (pre), P1 (post1), GT (label), Breast_mask (extra key 'breast') -> cache;
              writes manifest.csv (source geometry, cache shape, tumour volume before / after, label check)
    qc        PNG per case (axial slice through the tumour: post1, subtraction, outline) + contact sheet
Usage (server, cids env; CPU only)
    python scripts/s16a_external_cache.py parity --pre <..._0000.nii.gz> --post <..._0001.nii.gz> --label <...nii.gz> --npz <cache.npz>
    python scripts/s16a_external_cache.py verify  --raw ~/data/external/yunnan_dce/raw
    python scripts/s16a_external_cache.py unzip   --raw ~/data/external/yunnan_dce/raw
    python scripts/s16a_external_cache.py convert --raw ~/data/external/yunnan_dce/raw --out ~/data/external/yunnan_dce/cache --workers 4
    python scripts/s16a_external_cache.py qc      --out ~/data/external/yunnan_dce/cache
AMBL (after s16b recovered the true geometry; images + masks rewritten with that affine first):
    python scripts/s16a_external_cache.py convert_ambl --raw ~/data/external/ambl/raw --out ~/data/external/ambl/cache --workers 4
    python scripts/s16a_external_cache.py qc --out ~/data/external/ambl/cache
    label = malignant mask (_tum); extra key 'sus' = all lesions with their own numbers (benign = sus components
    not overlapping the label); benign-only patients get an empty label (flagged in the manifest by n_tum = 0)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

PATCH_SIZE = (128, 128, 64)
ZENODO_YUNNAN = "8068383"


def transform(pre, post, label, extra=None, keep_labels=()):
    """Exact MAMA-MIA cache transform. pre/post/label/extra: file paths (extra: dict name -> path).
    Extras named in keep_labels keep their integer values (e.g. one number per lesion); others become 0/1."""
    from monai.transforms import (Compose, ConcatItemsd, CropForegroundd, DeleteItemsd, EnsureChannelFirstd,
                                  EnsureTyped, LoadImaged, Orientationd, ScaleIntensityRangePercentilesd,
                                  Spacingd, SpatialPadd)
    extra = extra or {}
    img_keys = ["image_pre", "image_post"]
    lab_keys = ["label"] + list(extra)
    all_keys = img_keys + lab_keys
    t = Compose([
        LoadImaged(keys=all_keys),
        EnsureChannelFirstd(keys=all_keys),
        Orientationd(keys=all_keys, axcodes="RAS"),
        Spacingd(keys=all_keys, pixdim=(1.0, 1.0, 1.0),
                 mode=tuple(["bilinear"] * 2 + ["nearest"] * len(lab_keys))),
        ScaleIntensityRangePercentilesd(keys=img_keys, lower=1, upper=99, b_min=0.0, b_max=1.0, clip=True),
        CropForegroundd(keys=all_keys, source_key="image_post"),
        ConcatItemsd(keys=img_keys, name="image", dim=0),
        DeleteItemsd(keys=img_keys),
        SpatialPadd(keys=["image"] + lab_keys, spatial_size=PATCH_SIZE),
        EnsureTyped(keys=["image"] + lab_keys),
    ])
    d = t(dict(image_pre=str(pre), image_post=str(post), label=str(label), **{k: str(v) for k, v in extra.items()}))
    out = dict(image=d["image"].numpy().astype(np.float16), label=(d["label"].numpy() > 0).astype(np.uint8))
    for k in extra:
        v = d[k].numpy()
        out[k] = np.rint(v).astype(np.uint8) if k in keep_labels else (v > 0).astype(np.uint8)
    return out


def md5(path, chunk=1 << 22):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


# ----------------------------------------------------------------------------------------------------------------
def step_parity(a):
    got = transform(a.pre, a.post, a.label)
    ref = np.load(Path(a.npz).expanduser())
    ri, rl = ref["image"], ref["label"]
    print(f"shape new {got['image'].shape} / cache {ri.shape}; label new {got['label'].shape} / cache {rl.shape}")
    if got["image"].shape != ri.shape or got["label"].shape != rl.shape:
        raise SystemExit("PARITY FAIL: shapes differ")
    di = np.abs(got["image"].astype(np.float32) - ri.astype(np.float32))
    lab_eq = int((got["label"] != (rl > 0)).sum())
    print(f"image max |diff| {di.max():.5f}, mean {di.mean():.6f}, voxels > 1e-3: {int((di > 1e-3).sum())}; "
          f"label voxels differing: {lab_eq} (tumour {int(rl.sum())})")
    ok = di.max() <= 2e-3 and lab_eq == 0
    print("PARITY OK" if ok else "PARITY FAIL")
    if not ok:
        raise SystemExit(1)


def step_verify(a):
    import urllib.request
    raw = Path(a.raw).expanduser()
    rec = json.loads(urllib.request.urlopen(f"https://zenodo.org/api/records/{ZENODO_YUNNAN}", timeout=60).read())
    want = {f["key"]: f["checksum"].split(":", 1)[1] for f in rec["files"] if f["key"].endswith(".zip")}
    bad, missing = [], []
    for k in sorted(want, key=lambda s: (len(s), s)):
        p = raw / k
        if not p.exists():
            missing.append(k)
            continue
        if md5(p) != want[k]:
            bad.append(k)
    print(f"Zenodo lists {len(want)} zips | missing {len(missing)} {missing[:10]} | md5 mismatch {len(bad)} {bad}")
    (raw / "verify.json").write_text(json.dumps(dict(n=len(want), missing=missing, bad=bad), indent=1))
    print("VERIFY OK" if not bad and not missing else "VERIFY FAIL: re-download the listed files (wget -c is not "
          "enough for a corrupt file; delete or rename it first)")


def step_unzip(a):
    import zipfile
    raw = Path(a.raw).expanduser()
    dst = raw / "unzipped"
    dst.mkdir(exist_ok=True)
    zips = sorted(raw.glob("*.zip"), key=lambda p: (len(p.stem), p.stem))
    for z in zips:
        tgt = dst / z.stem
        if (tgt / "GT.nii.gz").exists() or any(tgt.rglob("GT.nii.gz")):
            continue
        with zipfile.ZipFile(z) as zf:
            zf.extractall(dst)
        print(f"  {z.name} extracted", flush=True)
    n = sum(1 for _ in dst.rglob("GT.nii.gz"))
    print(f"unzipped cases with GT: {n}")


def _case_files(case_dir):
    f = {k: next(case_dir.rglob(f"{k}.nii.gz"), None) for k in ("P0", "P1", "GT", "Breast_mask")}
    return f


def _convert_one(job):
    import nibabel as nib
    cid, case_dir, out_path = job
    f = _case_files(Path(case_dir))
    if not all(f[k] for k in ("P0", "P1", "GT")):
        return dict(cache_id=cid, status="missing files")
    g = nib.load(str(f["GT"]))
    zooms = [float(x) for x in g.header.get_zooms()[:3]]
    gt_ml = float((np.asanyarray(g.dataobj) > 0).sum() * np.prod(zooms) / 1000)
    extra = {"breast": f["Breast_mask"]} if f["Breast_mask"] else {}
    d = transform(f["P0"], f["P1"], f["GT"], extra)
    np.savez_compressed(out_path, **d)
    lab = d["label"][0]
    return dict(cache_id=cid, status="ok", src_shape="x".join(map(str, g.shape[:3])),
                src_spacing="x".join(f"{z:.3f}" for z in zooms), axcodes="".join(nib.aff2axcodes(g.affine)),
                cache_shape="x".join(map(str, lab.shape)), gt_ml_src=gt_ml, gt_ml_cache=float(lab.sum()) / 1000,
                vol_ratio=float(lab.sum()) / 1000 / max(gt_ml, 1e-6), breast_saved=bool(extra))


def step_convert(a):
    import pandas as pd
    raw = Path(a.raw).expanduser() / "unzipped"
    out = Path(a.out).expanduser() / "test"
    out.mkdir(parents=True, exist_ok=True)
    cases = sorted({p.parent for p in raw.rglob("GT.nii.gz")}, key=lambda p: (len(p.name), p.name))
    jobs = [(f"yunnan_{int(c.name):03d}" if c.name.isdigit() else f"yunnan_{c.name}", str(c),
             str(out / (f"yunnan_{int(c.name):03d}" if c.name.isdigit() else f"yunnan_{c.name}") ) + ".npz")
            for c in cases]
    jobs = [j for j in jobs if not Path(j[2]).exists()] if not a.redo else jobs
    print(f"converting {len(jobs)} cases (of {len(cases)}) -> {out}", flush=True)
    rows = []
    if a.workers > 1:
        from concurrent.futures import ProcessPoolExecutor, as_completed
        with ProcessPoolExecutor(a.workers) as pool:
            futs = [pool.submit(_convert_one, j) for j in jobs]
            for i, fu in enumerate(as_completed(futs)):
                try:
                    rows.append(fu.result())
                except Exception as e:                       # keep going; reported in the manifest
                    rows.append(dict(cache_id="?", status=f"ERROR {e}"))
                if (i + 1) % 10 == 0:
                    print(f"  {i + 1}/{len(jobs)}", flush=True)
    else:
        for j in jobs:
            try:
                rows.append(_convert_one(j))
            except Exception as e:
                rows.append(dict(cache_id=j[0], status=f"ERROR {e}"))
    mf = Path(a.out).expanduser() / "manifest.csv"
    old = pd.read_csv(mf) if mf.exists() and not a.redo else None
    df = pd.DataFrame(rows)
    if old is not None:
        df = pd.concat([old[~old.cache_id.isin(df.cache_id)], df]) if len(df) else old
    df = df.sort_values("cache_id")
    df.to_csv(mf, index=False)
    ok = df[df.status == "ok"]
    print(f"\nok {len(ok)} / {len(df)}; problems: {df[df.status != 'ok'][['cache_id', 'status']].to_dict('records')}")
    if len(ok):
        print(f"source spacing (most common): {ok.src_spacing.mode().iloc[0]} | axcodes: {ok.axcodes.value_counts().to_dict()}")
        print(f"tumour volume ml (source) median {ok.gt_ml_src.median():.2f}, range {ok.gt_ml_src.min():.2f}-{ok.gt_ml_src.max():.2f}")
        print(f"volume ratio cache/source median {ok.vol_ratio.median():.3f}, min {ok.vol_ratio.min():.3f}, max {ok.vol_ratio.max():.3f}")
        tiny = ok[ok.gt_ml_cache < 0.1]
        print(f"cases with tumour < 0.1 ml after resampling: {len(tiny)} {tiny.cache_id.tolist()[:10]}")
    print(f"-> {out}  (manifest {mf})")


def _ambl_one(job):
    """AMBL: rewrite the four volumes with the recovered affine (S16b), then the exact cache transform."""
    import tempfile
    import nibabel as nib
    cid, files, affine, out_path = job
    A = np.array(json.loads(affine), float)
    zooms = np.linalg.norm(A[:3, :3], axis=0)
    with tempfile.TemporaryDirectory() as td:
        paths = {}
        for k, f in files.items():
            arr = np.asanyarray(nib.load(f).dataobj)
            arr = arr.astype(np.float32) if k in ("pre", "post") else np.rint(arr).astype(np.uint8)
            paths[k] = Path(td) / f"{k}.nii.gz"
            nib.save(nib.Nifti1Image(arr, A), str(paths[k]))
            if k == "tum":
                gt_ml = float((arr > 0).sum() * np.prod(zooms) / 1000)
            if k == "sus":
                n_lab = int(len(np.unique(arr)) - 1)
        d = transform(paths["pre"], paths["post"], paths["tum"], {"sus": paths["sus"]}, keep_labels=("sus",))
    np.savez_compressed(out_path, **d)
    lab = d["label"][0]
    return dict(cache_id=cid, status="ok", spacing="x".join(f"{z:.3f}" for z in zooms), axcodes="".join(nib.aff2axcodes(A)),
                cache_shape="x".join(map(str, lab.shape)), gt_ml_src=gt_ml, gt_ml_cache=float(lab.sum()) / 1000,
                vol_ratio=float(lab.sum()) / 1000 / gt_ml if gt_ml > 0 else np.nan, sus_labels_src=n_lab,
                sus_labels_cache=int(len(np.unique(d["sus"])) - 1))


def step_convert_ambl(a):
    import pandas as pd
    raw = Path(a.raw).expanduser()
    geo = pd.read_csv(Path(a.geometry).expanduser() if a.geometry else raw / "geometry" / "geometry.csv")
    pts = pd.read_csv(raw / "BreastDCEDL_AMBL_paitents.csv")
    geo = geo.merge(pts[["pid", "n_tum", "n_sus", "n_bng"]], on="pid", how="left")
    out = Path(a.out).expanduser() / "test"
    out.mkdir(parents=True, exist_ok=True)
    dce, st = raw / "unpacked" / "dce", raw / "unpacked" / "sus_tum"
    jobs, rows = [], []
    for r in geo.itertuples():
        num = r.pid.split("_")[1]
        cid = f"ambl_{num}"
        files = dict(pre=dce / f"{num}sh_dce_acq0.nii.gz", post=dce / f"{num}sh_dce_acq1.nii.gz",
                     tum=st / f"{r.pid}_tum.nii.gz", sus=st / f"{r.pid}_sus.nii.gz")
        if r.status != "ok":
            rows.append(dict(cache_id=cid, status=f"skipped: geometry {r.status}"))
            continue
        if not all(f.exists() for f in files.values()):
            rows.append(dict(cache_id=cid, status="missing files"))
            continue
        if (out / f"{cid}.npz").exists() and not a.redo:
            continue
        jobs.append((cid, {k: str(v) for k, v in files.items()}, r.affine_ras, str(out / f"{cid}.npz")))
    print(f"converting {len(jobs)} AMBL cases -> {out}", flush=True)
    if a.workers > 1:
        from concurrent.futures import ProcessPoolExecutor, as_completed
        with ProcessPoolExecutor(a.workers) as pool:
            futs = {pool.submit(_ambl_one, j): j[0] for j in jobs}
            for i, fu in enumerate(as_completed(futs)):
                try:
                    rows.append(fu.result())
                except Exception as e:
                    rows.append(dict(cache_id=futs[fu], status=f"ERROR {e}"))
                if (i + 1) % 10 == 0:
                    print(f"  {i + 1}/{len(jobs)}", flush=True)
    else:
        for j in jobs:
            try:
                rows.append(_ambl_one(j))
            except Exception as e:
                rows.append(dict(cache_id=j[0], status=f"ERROR {e}"))
    mf = Path(a.out).expanduser() / "manifest.csv"
    df = pd.DataFrame(rows)
    if mf.exists() and not a.redo:
        old = pd.read_csv(mf)
        df = pd.concat([old[~old.cache_id.isin(df.cache_id)], df]) if len(df) else old
    meta = geo.assign(cache_id="ambl_" + geo.pid.str.split("_").str[1])[["cache_id", "pid", "tcpid", "n_tum", "n_sus", "n_bng"]]
    df = df.drop(columns=[c for c in ("pid", "tcpid", "n_tum", "n_sus", "n_bng") if c in df], errors="ignore").merge(meta, on="cache_id", how="left")
    df = df.sort_values("cache_id")
    df.to_csv(mf, index=False)
    ok = df[df.status == "ok"]
    print(f"\nok {len(ok)} / {len(df)}; problems: {df[df.status != 'ok'][['cache_id', 'status']].to_dict('records')}")
    if len(ok):
        can = ok[ok.n_tum > 0]
        print(f"with cancer {len(can)}, benign only {int((ok.n_tum == 0).sum())}, cancer + benign {int(((ok.n_tum > 0) & (ok.n_bng > 0)).sum())}")
        print(f"spacing (most common): {ok.spacing.mode().iloc[0]} | axcodes: {ok.axcodes.value_counts().to_dict()}")
        print(f"tumour ml (source, true mm) median {can.gt_ml_src.median():.2f}, range {can.gt_ml_src.min():.2f}-{can.gt_ml_src.max():.2f}")
        print(f"volume ratio cache/source median {can.vol_ratio.median():.3f}, min {can.vol_ratio.min():.3f}, max {can.vol_ratio.max():.3f}")
        lost = ok[ok.sus_labels_cache < ok.sus_labels_src]
        print(f"lesion labels lost by resampling (tiny lesions): {len(lost)} {lost.cache_id.tolist()[:10]}")
    print(f"-> {out}  (manifest {mf})")


def step_qc(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = Path(a.out).expanduser()
    files = sorted((out / "test").glob("*.npz"))
    qdir = out / "qc"; qdir.mkdir(exist_ok=True)
    tiles = []
    for f in files:
        d = np.load(f)
        img, lab = d["image"].astype(np.float32), d["label"][0] > 0
        z = int(np.argmax(lab.sum((0, 1)))) if lab.any() else lab.shape[2] // 2
        sub = np.clip(img[1] - img[0], 0, None)
        fig, ax = plt.subplots(1, 3, figsize=(9, 3.2))
        for i, (arr, t) in enumerate(((img[0], "pre"), (img[1], "post1"), (sub, "post1 - pre"))):
            ax[i].imshow(arr[:, :, z].T, cmap="gray", origin="lower")
            if lab[:, :, z].any():
                ax[i].contour(lab[:, :, z].T.astype(float), levels=[0.5], colors="lime", linewidths=0.8)
            ax[i].set_title(t, fontsize=8); ax[i].axis("off")
        fig.suptitle(f"{f.stem}  shape {lab.shape}  tumour {lab.sum() / 1000:.1f} ml  z={z}", fontsize=8)
        fig.tight_layout(); fig.savefig(qdir / f"{f.stem}.png", dpi=90); plt.close(fig)
        tiles.append((f.stem, sub.max(axis=2), lab.any(axis=2)))
    if tiles:
        cols = 10; rws = int(np.ceil(len(tiles) / cols))
        fig, axs = plt.subplots(rws, cols, figsize=(cols * 1.8, rws * 1.9))
        for ax in np.atleast_1d(axs).ravel():
            ax.axis("off")
        for ax, (n, mip, l) in zip(np.atleast_1d(axs).ravel(), tiles):
            ax.imshow(mip.T, cmap="gray", origin="lower")
            if l.any():
                ax.contour(l.T.astype(float), levels=[0.5], colors="lime", linewidths=0.6)
            ax.set_title(n, fontsize=6)
        fig.suptitle("External cache QC: subtraction MIP (axial), expert tumour outline in green", fontsize=9)
        fig.tight_layout(); fig.savefig(out / "contact_sheet.png", dpi=110); plt.close(fig)
    print(f"QC: {len(files)} cases -> {qdir}, contact sheet {out / 'contact_sheet.png'}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="step", required=True)
    p = sub.add_parser("parity")
    for k in ("pre", "post", "label", "npz"):
        p.add_argument(f"--{k}", required=True)
    for name in ("verify", "unzip"):
        q = sub.add_parser(name)
        q.add_argument("--raw", required=True)
    c = sub.add_parser("convert")
    c.add_argument("--raw", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--workers", type=int, default=1)
    c.add_argument("--redo", action="store_true")
    b = sub.add_parser("convert_ambl")
    b.add_argument("--raw", required=True)
    b.add_argument("--geometry", default="", help="geometry.csv from s16b (default <raw>/geometry/geometry.csv)")
    b.add_argument("--out", required=True)
    b.add_argument("--workers", type=int, default=1)
    b.add_argument("--redo", action="store_true")
    q = sub.add_parser("qc")
    q.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    dict(parity=step_parity, verify=step_verify, unzip=step_unzip, convert=step_convert, convert_ambl=step_convert_ambl, qc=step_qc)[a.step](a)


if __name__ == "__main__":
    main()

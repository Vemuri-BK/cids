"""S16b: recover the true voxel geometry of BreastDCEDL_AMBL from the original TCIA DICOM (no model, no scoring).

Problem: the AMBL NIfTI files (Zenodo 17253223) carry an identity affine (spacing 1 x 1 x 1 mm, 'RAS'), shape
(slices, 512, 512); the real pixel spacing, slice spacing and orientation were lost in the DICOM -> NIfTI conversion.
Without them every size in mm is wrong and the 1 mm cache would be distorted.

Fix, per patient (TCIA id = 'tcpid' column of BreastDCEDL_AMBL_paitents.csv):
  1. NBIA public API getSeries -> the DCE series 'AX ... MultiPhase' (not 'Registered') whose image count is a whole
     multiple of the NIfTI slice count (one study per patient in AMBL; checked)
  2. download a few single DICOM images from that series (getSOPInstanceUIDs + getSingleImage; ~0.5 MB each)
  3. match each DICOM image to the NIfTI volumes (acq0..acq4) by pixel correlation over every slice and the 8
     in-plane flips / transposes -> which NIfTI slice and which in-plane mapping it is (must be near-exact)
  4. build the NIfTI index -> patient (LPS) mm affine from ImagePositionPatient, ImageOrientationPatient and
     PixelSpacing of the matched images; slice step from two matched images of the same phase
Outputs (<out>): geometry.csv (one row per patient: spacing, slice step, match quality, affine as JSON), dicom/ (cache).
A patient is 'ok' only if every matched image has correlation >= 0.999 and the slice step is consistent.
Usage (server, cids env; needs pydicom: pip install pydicom)
    python -u scripts/s16b_ambl_geometry.py --raw ~/data/external/ambl/raw --pid sh_10189 --out /tmp/ambl_probe   # probe
    python -u scripts/s16b_ambl_geometry.py --raw ~/data/external/ambl/raw              # all patients
"""
from __future__ import annotations

import argparse
import io
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

API = "https://services.cancerimagingarchive.net/nbia-api/services/v1/"
COLLECTION = "Advanced-MRI-Breast-Lesions"
N_IMAGES = 4                                   # DICOM images downloaded per patient


# ------------------------------------------------------------------------------------------- pure geometry (tested)
def inplane_maps():
    """The 8 ways a (rows, cols) DICOM image can sit in a NIfTI slice: (transpose, flip_r, flip_c)."""
    return [(t, fr, fc) for t in (False, True) for fr in (False, True) for fc in (False, True)]


def apply_map(img, m):
    t, fr, fc = m
    a = img.T if t else img
    if fr:
        a = a[::-1, :]
    if fc:
        a = a[:, ::-1]
    return a


def ij_to_rc(i, j, m, shape_ij):
    """NIfTI in-slice index (i, j) -> DICOM (row, col) for map m (inverse of apply_map). shape_ij = slice shape."""
    t, fr, fc = m
    ii = shape_ij[0] - 1 - i if fr else i
    jj = shape_ij[1] - 1 - j if fc else j
    return (jj, ii) if t else (ii, jj)


def normalize_vols(vols):
    """phase -> (z-scored slices as (S, I*J) float32, (I, J)); computed once per patient."""
    out = {}
    for p, v in vols.items():
        f = v.reshape(v.shape[0], -1).astype(np.float32)
        out[p] = ((f - f.mean(1, keepdims=True)) / (f.std(1, keepdims=True) + 1e-9), v.shape[1:])
    return out


def best_match(dcm_img, vols, normed=None):
    """vols: dict phase -> array (S, I, J). Returns (corr, phase, k, map) of the best-correlated NIfTI slice."""
    normed = normed or normalize_vols(vols)
    best = (-2.0, None, None, None)
    d = dcm_img.astype(np.float32)
    for m in inplane_maps():
        a = apply_map(d, m)
        a = ((a - a.mean()) / (a.std() + 1e-9)).ravel()
        for p, (z, shp) in normed.items():
            if tuple(shp) != apply_map(d, m).shape:
                continue
            c = z @ a / a.size
            k = int(np.argmax(c))
            if c[k] > best[0]:
                best = (float(c[k]), p, k, m)
    return best


def build_affine(matches, shape_ij):
    """matches: list of dict(k, map, ipp, iop, ps). Returns 4x4 affine NIfTI (k, i, j) -> LPS mm, and slice step."""
    m0 = matches[0]
    X, Y = np.array(m0["iop"][:3], float), np.array(m0["iop"][3:], float)
    ps_r, ps_c = float(m0["ps"][0]), float(m0["ps"][1])
    n = np.cross(X, Y)
    ks = np.array([mm["k"] for mm in matches], float)
    proj = np.array([np.dot(np.array(mm["ipp"], float), n) for mm in matches])
    steps = [(proj[b] - proj[a]) / (ks[b] - ks[a]) for a in range(len(ks)) for b in range(a + 1, len(ks)) if ks[b] != ks[a]]
    if not steps:
        raise ValueError("need two matched images on different slices")
    step = float(np.median(steps))
    # position of voxel (k, i, j): IPP(k) + X * c * ps_c + Y * r * ps_r, with (r, c) = ij_to_rc(i, j)
    t, fr, fc = m0["map"]
    I, J = shape_ij
    ipp0 = np.array(m0["ipp"], float) - n * step * m0["k"]        # IPP of NIfTI slice k = 0 (same in-plane origin)
    A = np.eye(4)
    A[:3, 0] = n * step                                           # d/dk
    # d/di and d/dj through (r, c)
    di_r, di_c = (0, 1) if t else (1, 0)                          # without flips: i drives r (or c if transposed)
    dj_r, dj_c = (1, 0) if t else (0, 1)
    si = -1.0 if fr else 1.0
    sj = -1.0 if fc else 1.0
    A[:3, 1] = si * (Y * ps_r * di_r + X * ps_c * di_c)
    A[:3, 2] = sj * (Y * ps_r * dj_r + X * ps_c * dj_c)
    r0, c0 = ij_to_rc(0, 0, m0["map"], shape_ij)
    A[:3, 3] = ipp0 + X * c0 * ps_c + Y * r0 * ps_r
    return A, step


def lps_to_ras(A):
    F = np.diag([-1.0, -1.0, 1.0, 1.0])
    return F @ A


# ------------------------------------------------------------------------------------------- network
def get(endpoint, timeout=120, retries=3, **params):
    url = API + endpoint + "?" + urllib.parse.urlencode(params)
    for i in range(retries):
        try:
            return urllib.request.urlopen(url, timeout=timeout).read()
        except Exception as e:                                  # transient network errors
            if i == retries - 1:
                raise RuntimeError(f"{endpoint} failed: {e}")
            time.sleep(5 * (i + 1))


def choose_series(series, n_slices):
    def ok(s):
        d = (s.get("SeriesDescription") or "").lower()
        c = int(s.get("ImageCount") or 0)
        return "multiphase" in d and not d.startswith("registered") and c and c % n_slices == 0
    cand = [s for s in series if ok(s)]
    if not cand:
        cand = [s for s in series if int(s.get("ImageCount") or 0) == n_slices and "vibrant" in (s.get("SeriesDescription") or "").lower()
                and not (s.get("SeriesDescription") or "").lower().startswith("registered")]
    return sorted(cand, key=lambda s: -int(s.get("ImageCount") or 0))[0] if cand else None


def main(argv=None):
    import nibabel as nib
    import pandas as pd
    import pydicom
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--pid", default="", help="only this patient (e.g. sh_10189)")
    a = ap.parse_args(argv)
    raw = Path(a.raw).expanduser()
    out = Path(a.out).expanduser() if a.out else raw / "geometry"
    (out / "dicom").mkdir(parents=True, exist_ok=True)
    dce = next((p for p in (raw / "unpacked" / "dce", raw / "peek" / "dce") if p.exists()), None)
    if dce is None:
        raise SystemExit("no unpacked dce/ folder (unpacked/dce or peek/dce)")
    pts = pd.read_csv(raw / "BreastDCEDL_AMBL_paitents.csv")
    done = set(pd.read_csv(out / "geometry.csv").pid) if (out / "geometry.csv").exists() else set()
    rows = pd.read_csv(out / "geometry.csv").to_dict("records") if done else []
    todo = [r for r in pts.itertuples() if r.pid not in done and (not a.pid or r.pid == a.pid)]
    if a.limit:
        todo = todo[:a.limit]
    for r in todo:
        num = r.pid.split("_")[1]
        files = {p: dce / f"{num}sh_dce_acq{p}.nii.gz" for p in range(5)}
        files = {p: f for p, f in files.items() if f.exists()}
        rec = dict(pid=r.pid, tcpid=r.tcpid, status="")
        try:
            if 0 not in files:
                raise RuntimeError("acq0 NIfTI not found (still unpacking?)")
            vols = {p: np.asarray(nib.load(str(f)).dataobj, dtype=np.float32) for p, f in files.items()}
            S, I, J = vols[0].shape
            series = json.loads(get("getSeries", Collection=COLLECTION, PatientID=r.tcpid))
            s = choose_series(series, S)
            if s is None:
                raise RuntimeError(f"no DCE series with a multiple of {S} images")
            uid = s["SeriesInstanceUID"]
            sops = [x["SOPInstanceUID"] for x in json.loads(get("getSOPInstanceUIDs", SeriesInstanceUID=uid))]
            pick = [sops[int(q)] for q in np.linspace(0, len(sops) - 1, N_IMAGES)]
            normed = normalize_vols(vols)
            matches = []
            for sop in pick:
                f = out / "dicom" / f"{r.pid}_{sop[-16:]}.dcm"
                if not f.exists():
                    f.write_bytes(get("getSingleImage", SeriesInstanceUID=uid, SOPInstanceUID=sop))
                ds = pydicom.dcmread(io.BytesIO(f.read_bytes()))
                corr, p, k, m = best_match(ds.pixel_array, vols, normed)
                matches.append(dict(corr=corr, phase=p, k=k, map=m, ipp=[float(v) for v in ds.ImagePositionPatient],
                                    iop=[float(v) for v in ds.ImageOrientationPatient], ps=[float(v) for v in ds.PixelSpacing],
                                    thick=float(getattr(ds, "SliceThickness", np.nan) or np.nan),
                                    sbs=float(getattr(ds, "SpacingBetweenSlices", np.nan) or np.nan),
                                    tpos=int(getattr(ds, "TemporalPositionIdentifier", 0) or 0)))
            good = [mm for mm in matches if mm["corr"] >= 0.999]
            maps = {tuple(mm["map"]) for mm in good}
            A, step = build_affine(good, (I, J)) if len(good) >= 2 and len(maps) == 1 else (None, np.nan)
            rec.update(series=s.get("SeriesDescription"), series_uid=uid, n_images=int(s.get("ImageCount")), shape=f"{S}x{I}x{J}",
                       ps_row=matches[0]["ps"][0], ps_col=matches[0]["ps"][1], slice_thickness=matches[0]["thick"],
                       spacing_between=matches[0]["sbs"], slice_step=step, min_corr=min(mm["corr"] for mm in matches),
                       matched=len(good), phases="+".join(str(mm["phase"]) for mm in matches),
                       slices="+".join(str(mm["k"]) for mm in matches), inplane_map=str(next(iter(maps))) if maps else "",
                       affine_ras=json.dumps(lps_to_ras(A).round(6).tolist()) if A is not None else "")
            consistent = A is not None and (np.isnan(rec["spacing_between"]) or abs(abs(step) - rec["spacing_between"]) < 0.05)
            rec["status"] = "ok" if consistent else "check"
        except Exception as e:
            rec["status"] = f"ERROR {e}"
        rows.append(rec)
        pd.DataFrame(rows).to_csv(out / "geometry.csv", index=False)
        print(f"{r.pid} ({r.tcpid}): {rec['status']} | spacing {rec.get('ps_row', '?')} x {rec.get('ps_col', '?')} | "
              f"slice step {rec.get('slice_step', '?')} | min corr {rec.get('min_corr', '?')} | map {rec.get('inplane_map', '')}",
              flush=True)
    df = pd.DataFrame(rows)
    print(f"\n{(df.status == 'ok').sum()} ok / {len(df)} | -> {out / 'geometry.csv'}")
    if (df.status != "ok").any():
        print(df[df.status != "ok"][["pid", "tcpid", "status"]].to_string(index=False))


if __name__ == "__main__":
    main()

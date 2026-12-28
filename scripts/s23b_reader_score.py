"""S23B: score a reader-study answer file against the server-only key (S23A).

Per case (study cases only; the practice case is skipped):
    right_choice   the option the expert mask supports: the shown option with the highest Dice if that Dice >= 0.5,
                   else 'none' (the S15E reader rule)
    choice_ok      reader answer == right_choice
    final_dice     Dice of what the system would end with after the reader's answer:
                     A / B / C  -> that option's Dice
                     none + click -> CLICK STEP: the Finder blob within 5 mm of the click (its Dice), else the click needs
                                     the Click tool (nnInteractive, GPU; final_dice left empty, needs_click_tool = 1)
                     none + 'cannot see a tumour' -> no mask (Dice 0)
    click_in_tumour, click_dist_mm   click against the expert tumour mask (mm, 1 mm cache voxels)
Summary: choice accuracy at the first pass (primary: the answer given before any review) and final, per group, sure / unsure, complete failures (Dice < 0.1) automatic vs after the reader,
time (median active seconds) for choice-only vs click cases; the two no-outline cases are reported apart.
Development data only (training out-of-fold); a dry run by the student is a test of the pipeline, not reader data.
Outputs (<out>/<answers stem>/): per_case.csv, summary.json
Usage (server, cids env):
    python -u scripts/s23b_reader_score.py --answers ~/reading_study_answers_XX.csv
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
CUT = 0.5
NEAR_MM = 5.0


# ------------------------------------------------------------------------------------------ pure functions
def read_answers(path):
    a = pd.read_csv(path, comment="#", dtype={"answer": str, "confidence": str})
    a = a[a.case.astype(str).str.len() > 0]
    return a.set_index("case")


def right_choice(row, cut=CUT):
    shown = [k for k in str(row.options_shown) if k in "ABC"] if isinstance(row.options_shown, str) else []
    if not shown:
        return "none"
    best = max(shown, key=lambda k: (float(getattr(row, f"opt_{k}")), -ord(k)))
    return best if float(getattr(row, f"opt_{best}")) >= cut else "none"


def blob_dice(inter, size, G):
    s = float(size) + float(G)
    return 0.0 if s == 0 else 2.0 * float(inter) / s


def nearest_blob(lab, p, ks):
    """Distance (mm) from voxel p to each candidate label k; returns (k, dist) of the nearest, or (None, inf)."""
    best = (None, np.inf)
    for k in ks:
        idx = np.argwhere(lab == k)
        if len(idx):
            d = float(np.sqrt(((idx - np.asarray(p)) ** 2).sum(1)).min())
            if d < best[1]:
                best = (int(k), d)
    return best


def dist_to_mask(m, p):
    idx = np.argwhere(m)
    return float(np.sqrt(((idx - np.asarray(p)) ** 2).sum(1)).min()) if len(idx) else np.inf


def summarise(pc):
    s = pc[pc.answered]
    out = dict(n_cases=int(len(pc)), n_answered=int(len(s)),
               choice_accuracy_first_pass=float(s.first_pass_ok.dropna().astype(float).mean()) if s.first_pass_ok.notna().any() else np.nan,
               choice_accuracy=float(s.choice_ok.mean()) if len(s) else np.nan,
               n_changed_after_first_pass=int(s.changed_after_first_pass.sum()),
               accuracy_by_group={g: float(v.choice_ok.mean()) for g, v in s.groupby("group")},
               n_by_group={g: int(len(v)) for g, v in s.groupby("group")},
               accuracy_sure=float(s[s.confidence == "sure"].choice_ok.mean()) if (s.confidence == "sure").any() else np.nan,
               accuracy_unsure=float(s[s.confidence == "unsure"].choice_ok.mean()) if (s.confidence == "unsure").any() else np.nan,
               n_unsure=int((s.confidence == "unsure").sum()),
               fail01_automatic=int((s.jury_dice < 0.1).sum()),
               fail01_after_reader=int((s.final_dice.fillna(np.inf) < 0.1).sum()),
               needs_click_tool=int(s.needs_click_tool.sum()),
               mean_dice_automatic=float(s.jury_dice.mean()),
               mean_dice_after_reader_known=float(s.final_dice.mean()),
               median_active_s_choice=float(s[(s.answer != "none") & s.has_options].active_s.median()),
               median_active_s_click=float(s[(s.answer == "none") & s.has_options].active_s.median()),
               median_active_s_no_outline_cases=float(s[~s.has_options].active_s.median()),
               total_active_min=float(s.active_s.sum() / 60), total_wall_min=float(s.wall_s.sum() / 60))
    return {k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in out.items()}


# ------------------------------------------------------------------------------------------ main
def main(argv=None):
    ap = argparse.ArgumentParser()
    O = ROOT / "outputs"
    ap.add_argument("--answers", required=True)
    ap.add_argument("--key", default=str(O / "s23a_reader_study" / "key.csv"))
    ap.add_argument("--cache_root", default="~/data")
    ap.add_argument("--splits", default=str(ROOT / "configs" / "splits.csv"))
    ap.add_argument("--s3k", default=str(O / "s3k_radiomics"))
    ap.add_argument("--cases", default=str(O / "s3g_oof_masks" / "cases"))
    ap.add_argument("--out", default=str(O / "s23b_reader_score"))
    a = ap.parse_args(argv)
    from cids.data.cache import find_cache_root, load_case
    from cids.provenance import require_cases
    ans = read_answers(Path(a.answers).expanduser())
    key = pd.read_csv(Path(a.key).expanduser())
    key = key[key.role == "study"].set_index("label")
    missing = [c for c in key.index if c not in ans.index]
    if missing:
        raise SystemExit(f"answer file lacks cases {missing}: is it from this package?")
    tab = pd.read_csv(Path(a.s3k).expanduser() / "train_oof_table.csv")
    tab = tab[tab.k >= 0]
    root = find_cache_root(str(Path(a.cache_root).expanduser()))
    paths = dict(require_cases(pd.read_csv(a.splits), Path(root), "train"))
    cdir = Path(a.cases).expanduser()
    cdir = cdir if any(cdir.glob("*.npz")) else next(cdir.rglob("*.npz")).parent
    rows = []
    for lab_, k in key.iterrows():
        r = ans.loc[lab_]
        answer = str(r.answer) if isinstance(r.answer, str) else ""
        fp = r.get("first_pass_answer", "")
        fp = fp if isinstance(fp, str) else ""
        rc = right_choice(k)
        row = dict(case=lab_, group=k.group, options_shown=k.options_shown if isinstance(k.options_shown, str) else "",
                   has_options=isinstance(k.options_shown, str) and len(k.options_shown) > 0,
                   answer=answer, confidence=r.confidence if isinstance(r.confidence, str) else "",
                   answered=bool(answer), right_choice=rc, choice_ok=answer == rc, jury_dice=float(k.jury_dice),
                   first_pass_answer=fp, first_pass_ok=(fp == rc) if fp else np.nan,
                   changed_after_first_pass=int(r.get("changed_after_first_pass", 0) or 0) if fp else 0,
                   final_dice=np.nan, needs_click_tool=False, click_in_tumour=np.nan, click_dist_mm=np.nan,
                   near_blob=np.nan, near_blob_mm=np.nan, active_s=float(r.active_s), wall_s=float(r.wall_s),
                   n_slices_seen=int(r.n_slices_seen), comment=r.comment if isinstance(r.comment, str) else "")
        if answer in ("A", "B", "C"):
            row["final_dice"] = float(k[f"opt_{answer}"])
        elif answer == "none":
            if int(r.no_tumour) == 1 or pd.isna(r.click_x):
                row["final_dice"] = 0.0
            else:
                p = (int(r.click_x), int(r.click_y), int(r.click_z))
                _, gt = load_case(paths[k.cache_id]); gt = gt > 0
                lab = np.load(cdir / f"{k.cache_id}.npz")["lab"]
                t = tab[tab.cache_id == k.cache_id].set_index("k")
                kk, d = nearest_blob(lab, p, list(t.index))
                row.update(click_in_tumour=bool(gt[p]), click_dist_mm=dist_to_mask(gt, p), near_blob=kk,
                           near_blob_mm=d)
                if kk is not None and d <= NEAR_MM:
                    row["final_dice"] = blob_dice(t.loc[kk, "inter_vox"], t.loc[kk, "size_vox"], t.loc[kk, "gt_vox"])
                else:
                    row["needs_click_tool"] = True
        rows.append(row)
    pc = pd.DataFrame(rows)
    out = Path(a.out).expanduser() / Path(a.answers).stem
    out.mkdir(parents=True, exist_ok=True)
    pc.to_csv(out / "per_case.csv", index=False)
    s = summarise(pc)
    (out / "summary.json").write_text(json.dumps(s, indent=1))
    pd.set_option("display.width", 200)
    print(pc[["case", "group", "options_shown", "answer", "confidence", "right_choice", "choice_ok", "jury_dice",
              "final_dice", "click_dist_mm", "active_s"]].round(3).to_string(index=False))
    print(json.dumps(s, indent=1))
    print(f"-> {out}")


if __name__ == "__main__":
    main()

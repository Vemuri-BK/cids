"""S11H part 2 (EXPLORATORY, development data): run nnInteractive for the MOVED clicks that miss every SegResNet blob.

S11H (part 1, CPU) tested clicks moved off the perfect 'deep' point (interior, boundary, 2 / 5 / 10 mm). A moved click
within 5 mm of a SegResNet candidate picks that candidate (Cn) - robust in part 1 (right blob 0.99-1.00). A moved click
that misses every blob goes to nnInteractive, which needs the GPU, so part 1 could only bound it:
    pessimistic  the patient keeps the automatic mask        optimistic  the patient gets the deep-click result
R1 failed only under the pessimistic bound. Part 2 replaces both bounds with the real nnInteractive result for every
patient-click in S11H's needs_gpu.csv (74 patients, 497 patient-clicks), with exactly the S5m nnInteractive setup
(nnInteractive v1.0, one positive point, whole post-contrast volume on the 1 mm cache grid, raw tool mask; measured
with S5a answers: Dice vs expert, longest 3D diameter of the largest component).
The S11H rules (written 24 Dec, before any S11H metric) are re-evaluated unchanged with the real results:
    R1 robust: each queue, Dice<0.1 at off5 <= deep + 5          R2: dual_max Dice<0.1 <= current at every variant
Steps
    --step nni      nnInteractive env, GPU  -> <s11h_out>/nni_moved.csv (resumable; one row per patient-click)
    --step analyse  cids env, CPU           -> <s11h_out>/summary_part2.csv, verdict_part2.json
Usage (server)
    source ~/venvs/nni/bin/activate
    CUDA_VISIBLE_DEVICES=0 python -u scripts/s11h2_moved_clicks_nni.py --step nni --cache_root ~/data
    source ~/venvs/cids/bin/activate
    python -u scripts/s11h2_moved_clicks_nni.py --step analyse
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
import s11h_click_robustness as H  # noqa: E402


# ------------------------------------------------------------------------------------------ analysis (pure)
def evaluate_real(t, q, ck, deep, nm, queue, variant, rep):
    """As S11H.evaluate, but a moved click that misses every blob gets its REAL nnInteractive result (nm)."""
    sel = q[queue].to_numpy() == 1
    c = ck[(ck.variant == variant) & (ck.rep == rep)].set_index("cache_id").reindex(t.index)
    cn = sel & (c.cn_dist_mm <= H.D_MM).fillna(False).to_numpy()
    nn = sel & ~cn
    if variant == "deep":
        nd, ndiam = deep.dice.to_numpy(float), deep.diam.to_numpy(float)
    else:
        r = nm[(nm.variant == variant) & (nm.rep == rep)].set_index("cache_id").reindex(t.index)
        miss = nn & r.nni_dice.isna().to_numpy()
        if miss.any():
            raise SystemExit(f"{queue}/{variant}/rep {rep}: {int(miss.sum())} patient-clicks lack a part-2 "
                             f"nnInteractive result (e.g. {list(t.index[miss][:3])}); run --step nni first")
        nd, ndiam = r.nni_dice.to_numpy(float), r.nni_diam.to_numpy(float)
    d = np.where(cn, c.cn_dice, np.where(nn, nd, t.B_dice)).astype(float)
    diam = np.where(cn, c.cn_diam, np.where(nn, ndiam, t.A_diam)).astype(float)
    ok = H.category(diam) == H.category(t.X_diam)
    harm = sel & (d < t.B_dice.to_numpy() - H.HARM)
    return dict(mean_dice=float(d.mean()), fail01=int((d < 0.1).sum()), fail05=int((d < 0.5).sum()),
                cat_ok=float(ok.mean()), n_cn=int(cn.sum()), n_nni=int(nn.sum()), harmful=int(harm.sum()))


def summarise(t, q, ck, deep, nm):
    rows = []
    for queue in H.QUEUES:
        for v in H.VARIANTS:
            reps = [evaluate_real(t, q, ck, deep, nm, queue, v, r) for r in range(1 if v == "deep" else H.REPEATS)]
            rows.append(dict(queue=queue, variant=v, **pd.DataFrame(reps).mean().to_dict()))
    s = pd.DataFrame(rows)
    p = s.set_index(["queue", "variant"])
    r1 = {qq: bool(p.loc[(qq, "off5"), "fail01"] <= p.loc[(qq, "deep"), "fail01"] + 5) for qq in H.QUEUES}
    r2 = {v: bool(p.loc[("dual_max", v), "fail01"] <= p.loc[("current", v), "fail01"]) for v in H.VARIANTS}
    ver = dict(label="EXPLORATORY (S11H rules, unchanged)", R1=r1, R1_holds=all(r1.values()), R2=r2,
               R2_holds=all(r2.values()))
    return s, ver


# ------------------------------------------------------------------------------------------ steps
def make_session(a):
    """nnInteractive session with exactly S5m's setup (same constructor arguments and model folder)."""
    import inspect
    import os
    import torch
    import s5m_click_baselines as M
    from nnInteractive.inference.inference_session import nnInteractiveInferenceSession
    want = dict(device=torch.device("cuda:0"), use_torch_compile=False, verbose=False,
                torch_n_threads=os.cpu_count(), do_autozoom=True, use_pinned_memory=True)
    sig = inspect.signature(nnInteractiveInferenceSession.__init__).parameters
    kw = {k: v for k, v in want.items() if k in sig}
    s = nnInteractiveInferenceSession(**kw)
    s.initialize_from_trained_model_folder(str(Path(a.nni_model).expanduser()))
    return s, M.nni_mask


def measure(m, gt, body, ax):
    import s5a_answers as A
    r = A.answers(m, body, ax)
    diam = float(r["diameter_mm"]) if r["volume_ml"] > 0 and r["n_lesions"] > 0 else np.nan
    return A.dice(m, gt), diam


def step_nni(a, out, session_factory=make_session):
    from cids.data.cache import find_cache_root, load_case
    from cids.provenance import require_cases
    need = pd.read_csv(out / "needs_gpu.csv")
    ck = pd.read_csv(out / "clicks.csv")
    ck = ck.merge(need, on=["cache_id", "variant", "rep"], how="inner")
    if len(ck) != len(need):
        raise SystemExit(f"needs_gpu.csv has {len(need)} rows but only {len(ck)} match clicks.csv")
    ax = int(json.loads((Path(a.s5a_dir).expanduser() / "geometry.json").read_text())["lr_axis"])
    f = out / "nni_moved.csv"
    done = set(map(tuple, pd.read_csv(f)[["cache_id", "variant", "rep"]].values)) if f.exists() else set()
    todo = ck[[(c, v, r) not in done for c, v, r in ck[["cache_id", "variant", "rep"]].values]]
    print(f"S11H part 2 | {len(ck)} patient-clicks, {ck.cache_id.nunique()} patients ({len(ck) - len(todo)} done)", flush=True)
    if a.limit:
        todo = todo[todo.cache_id.isin(sorted(todo.cache_id.unique())[:a.limit])]
    if todo.empty:
        print(f"-> {f} (nothing to do)")
        return
    root = find_cache_root(str(Path(a.cache_root).expanduser()) if a.cache_root else "")
    cases = dict(require_cases(pd.read_csv(a.splits), root, "train"))
    session, nni_mask = session_factory(a)
    t0 = time.time()
    for i, (cid, g) in enumerate(todo.groupby("cache_id", sort=True)):
        img, gt = load_case(cases[cid])
        gt = gt > 0
        body = img[1] > 0
        rows = []
        for r in g.itertuples():
            p = tuple(int(v) for v in json.loads(r.click_xyz))
            s0 = time.time()
            m = nni_mask(session, img[1], p)
            dsc, diam = measure(m, gt, body, ax)
            rows.append(dict(cache_id=cid, variant=r.variant, rep=int(r.rep), click_xyz=r.click_xyz,
                             nni_dice=dsc, nni_diam=diam, nni_ml=float(m.sum()) / 1000, seconds=time.time() - s0))
        pd.DataFrame(rows).to_csv(f, mode="a", header=not f.exists(), index=False)
        if (i + 1) % 10 == 0 or i + 1 == todo.cache_id.nunique():
            print(f"  {i + 1}/{todo.cache_id.nunique()} patients | {(time.time() - t0) / 60:.1f} min", flush=True)
    print(f"-> {f}")


def step_analyse(a, out):
    t, q = H.base_table(a)
    ck = pd.read_csv(out / "clicks.csv")
    nm = pd.read_csv(out / "nni_moved.csv")
    deep = H.deep_rescue(t, ck)
    s, ver = summarise(t, q, ck, deep, nm)
    s.to_csv(out / "summary_part2.csv", index=False)
    (out / "verdict_part2.json").write_text(json.dumps(ver, indent=1))
    old = pd.read_csv(out / "summary.csv") if (out / "summary.csv").exists() else None
    pd.set_option("display.width", 200)
    print(f"S11H part 2 | {len(t)} patients | {len(nm)} real nnInteractive moved clicks\n")
    print("Dice<0.1 after one click (REAL nnInteractive for moved clicks) | queue x variant:")
    print(s.pivot(index="queue", columns="variant", values="fail01")[H.VARIANTS].round(1).to_string())
    print("\nmean Dice:")
    print(s.pivot(index="queue", columns="variant", values="mean_dice")[H.VARIANTS].round(4).to_string())
    print("\ncategory correct:")
    print(s.pivot(index="queue", columns="variant", values="cat_ok")[H.VARIANTS].round(3).to_string())
    print("\nharmful clicks / routed to nnInteractive:")
    print(s.pivot(index="queue", columns="variant", values="harmful")[H.VARIANTS].round(1).to_string())
    print(s.pivot(index="queue", columns="variant", values="n_nni")[H.VARIANTS].round(1).to_string())
    if old is not None:
        b = old.pivot_table(index=["queue", "variant"], columns="nni_bound", values="fail01")
        b["real"] = s.set_index(["queue", "variant"]).fail01
        print("\nDice<0.1: part-1 bounds vs real:\n" + b.round(1).to_string())
    print("\n" + json.dumps(ver, indent=1))
    print(f"-> {out}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", choices=["nni", "analyse"], required=True)
    ap.add_argument("--cache_root", default="")
    ap.add_argument("--splits", default=str(ROOT / "configs" / "splits.csv"))
    ap.add_argument("--s3v", default=str(ROOT / "outputs" / "s3v_review_agent_oof" / "outcomes.csv"))
    ap.add_argument("--s5a", default=str(ROOT / "outputs" / "s5a_answers" / "measures.csv"))
    ap.add_argument("--s5a_dir", default=str(ROOT / "outputs" / "s5a_answers"))
    ap.add_argument("--s5m", default=str(ROOT / "outputs" / "s5m_click_baselines" / "click_measures_nni.csv"))
    ap.add_argument("--queues", default=str(ROOT / "outputs" / "s11e2_dual_qc" / "queues.csv"))
    ap.add_argument("--out", default=str(ROOT / "outputs" / "s11h_click_robustness"))
    ap.add_argument("--nni_model", default="~/models/nnInteractive/nnInteractive_v1.0")
    ap.add_argument("--limit", type=int, default=0, help="only the first N patients (smoke test)")
    a = ap.parse_args(argv)
    out = Path(a.out).expanduser()
    dict(nni=step_nni, analyse=step_analyse)[a.step](a, out)


if __name__ == "__main__":
    main()

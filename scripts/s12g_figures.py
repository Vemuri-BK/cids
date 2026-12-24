"""S12g: paper figure drafts from saved CSV outputs (no new numbers). CPU, matplotlib only.

Figures (PNG + PDF in <out>):
    fig_qc_budget       complete failures left after one click vs review budget (S12c budget.csv): current, D,
                        dual-risk, plus no click and random (S12d a4_qc.csv)
    fig_jury_threshold  mean Dice and complete failures vs global jury threshold (S12c threshold.csv)
    fig_click_caliper   size-category accuracy: none / click / 2D caliper by reader SD / 3D caliper (S11I summary.csv,
                        reference R3D, current and dual-risk queues)
    fig_subgroups       jury - largest blob mean Dice with 95% CI per subgroup (S12b subgroups.csv)
    fig_selection       mean Dice and complete failures of the selection rules (S12d a2_selection.csv)
Each figure is skipped (with a message) if its input is missing.
Usage (server, cids env)
    python -u scripts/s12g_figures.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
COL = {"current": "#7f8c8d", "D": "#2e86c1", "dual_max": "#c0392b", "none": "#bbbbbb", "random": "#d5d8dc"}
LAB = {"current": "current QC", "D": "rejection-aware QC", "dual_max": "dual-risk QC"}
SEL = {"keep_all": "keep all blobs", "largest": "largest blob", "rel20": "blobs >= 20% of largest",
       "highest_prob": "most confident blob", "prob_x_volume": "confidence x volume", "lr_finder": "LR, 7 SegResNet clues",
       "B0": "jury, 7 SegResNet clues", "lr_all": "LR, 24 clues", "B0_rad": "radiomics jury (ours)",
       "perfect": "perfect selection"}


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    return plt


def save(fig, out, name):
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", dpi=200)
    print(f"  {name}")


def fig_qc_budget(a, out, plt):
    b = pd.read_csv(a.budget)
    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    none = float(b[b.arm == "none"].fail01.iloc[0])
    ax.axhline(none, color=COL["none"], ls="--", lw=1, label="no click")
    if Path(a.a4).exists():
        r = pd.read_csv(a.a4)
        r = r[r.qc.str.startswith("random")]
        ax.plot(r.budget * 100, r.after_fail01, color=COL["random"], marker="o", ms=3, label="random")
    for arm in ("current", "D", "dual_max"):
        g = b[b.arm == arm].sort_values("budget")
        ax.plot(g.budget * 100, g.fail01, color=COL[arm], marker="o", ms=3, label=LAB[arm])
    ax.set_xlabel("patients reviewed with one click (%)")
    ax.set_ylabel("complete failures left (Dice < 0.1)")
    ax.legend(frameon=False, fontsize=7)
    save(fig, out, "fig_qc_budget")


def fig_jury_threshold(a, out, plt):
    t = pd.read_csv(a.threshold)
    ref = t[t.threshold.astype(str).str.startswith("per-fold")]
    g = t[~t.threshold.astype(str).str.startswith("per-fold")].copy()
    g["t"] = g.threshold.astype(float)
    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    ax.plot(g.t, g.fail01, color="#c0392b", marker="o", ms=3)
    ax.set_xlabel("jury retention threshold")
    ax.set_ylabel("complete failures (Dice < 0.1)", color="#c0392b")
    ax2 = ax.twinx()
    ax2.plot(g.t, g.mean_dice, color="#2e86c1", marker="s", ms=3)
    ax2.set_ylabel("mean Dice", color="#2e86c1")
    ax2.set_ylim(0.70, 0.80)
    ax2.spines["top"].set_visible(False)
    ax.axvline(0.40, color="grey", ls="--", lw=0.8)
    ax.text(0.405, g.fail01.max() - 2, "frozen 0.40", fontsize=6, color="grey")
    if len(ref):
        ax.axhline(float(ref.fail01.iloc[0]), color="#c0392b", ls=":", lw=1)
        ax.text(g.t.min(), float(ref.fail01.iloc[0]) + 0.8, "per-fold thresholds", fontsize=7, color="#c0392b")
    save(fig, out, "fig_jury_threshold")


def fig_click_caliper(a, out, plt):
    s = pd.read_csv(a.caliper)
    s = s[s.reference == "R3D"]
    fig, ax = plt.subplots(figsize=(4.6, 3.6))
    none = float(s[s.help == "none"].cat_ok.iloc[0])
    ax.axhline(none, color=COL["none"], ls="--", lw=1, label="no help")
    for qu, ls in (("current", "-"), ("D", "-")):
        g = s[s.queue == qu]
        if g.empty:
            continue
        click = float(g[g.help == "click"].cat_ok.iloc[0])
        ax.axhline(click, color=COL[qu], ls=":", lw=1)
        for ty, mk in (("caliper 2D", "o"), ("caliper 3D", "s")):
            h = g[(g.help == ty) & (g.bias == 0)].sort_values("sd")
            ax.plot(h.sd, h.cat_ok, color=COL[qu], marker=mk, ms=3, ls=ls if ty.endswith("2D") else "--",
                    label=f"{LAB[qu]}: {ty}")
    ax.set_xlabel("caliper reader error, SD (mm)")
    ax.set_ylabel("size category correct (all 1,080)")
    ax.text(0.2, click + 0.0015, "one click (dotted)", fontsize=6)
    ax.legend(frameon=False, fontsize=6, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.22))
    save(fig, out, "fig_click_caliper")


def fig_subgroups(a, out, plt):
    d = pd.read_csv(a.subgroups)
    d = d[d.group != "mask quality"].reset_index(drop=True)
    head = {"source collection": "Source collection", "expert size": "Expert size category",
            "expert lesions": "Expert lesions"}
    rows, last = [], None
    for r in d.itertuples():
        if r.group != "all" and r.group != last:
            rows.append(("hdr", head.get(r.group, r.group)))
        last = r.group
        lab = f"all patients (n={r.n})" if r.group == "all" else f"   {r.level} (n={r.n})" + (" *" if r.n < 20 else "")
        rows.append(("row", lab, r.jury_minus_largest, r.jml_lo, r.jml_hi))
    y = np.arange(len(rows))[::-1]
    fig, ax = plt.subplots(figsize=(4.4, 0.27 * len(rows) + 0.9))
    labels = []
    for yy, r in zip(y, rows):
        if r[0] == "hdr":
            labels.append(r[1])
            continue
        _, lab, m, lo, hi = r
        ax.errorbar(m, yy, xerr=[[m - lo], [hi - m]], fmt="o", ms=3, color="#2e86c1", capsize=2)
        labels.append(lab)
    ax.axvline(0, color="grey", lw=0.8)
    ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=7)
    for t, r in zip(ax.get_yticklabels(), rows):
        if r[0] == "hdr":
            t.set_fontweight("bold")
    ax.set_xlabel("radiomics jury - largest blob, mean Dice (95% CI)")
    if any(r[0] == "row" and r[1].endswith("*") for r in rows):
        ax.text(1.0, 1.01, "* fewer than 20 patients", transform=ax.transAxes, ha="right", va="bottom", fontsize=6)
    save(fig, out, "fig_subgroups")


def fig_selection(a, out, plt):
    s = pd.read_csv(a.selection)
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    colors = ["#c0392b" if x == "B0_rad" else ("#7dcea0" if x == "perfect" else "#85929e") for x in s.arm]
    ax.scatter(s.fail01, s.mean_dice, c=colors, s=18)
    off = {"B0_rad": (-30, 6), "lr_all": (4, -8), "largest": (-20, -10), "prob_x_volume": (-40, 6), "B0": (4, -8),
           "highest_prob": (-30, 6)}
    for r in s.itertuples():
        ax.annotate(SEL.get(r.arm, r.arm), (r.fail01, r.mean_dice), fontsize=6,
                    xytext=off.get(r.arm, (3, 2)), textcoords="offset points")
    ax.set_xlabel("complete failures (Dice < 0.1)")
    ax.set_ylabel("mean Dice")
    save(fig, out, "fig_selection")


def main(argv=None):
    ap = argparse.ArgumentParser()
    O = ROOT / "outputs"
    ap.add_argument("--budget", default=str(O / "s12c_sensitivity" / "budget.csv"))
    ap.add_argument("--threshold", default=str(O / "s12c_sensitivity" / "threshold.csv"))
    ap.add_argument("--a4", default=str(O / "s12d_baselines_qc" / "a4_qc.csv"))
    ap.add_argument("--selection", default=str(O / "s12d_baselines_qc" / "a2_selection.csv"))
    ap.add_argument("--caliper", default=str(O / "s11i_caliper_robustness" / "summary.csv"))
    ap.add_argument("--subgroups", default=str(O / "s12b_subgroups" / "subgroups.csv"))
    ap.add_argument("--out", default=str(O / "s12g_figures"))
    a = ap.parse_args(argv)
    out = Path(a.out).expanduser(); out.mkdir(parents=True, exist_ok=True)
    plt = _plt()
    print("S12g figures:")
    for fn, need in ((fig_qc_budget, a.budget), (fig_jury_threshold, a.threshold), (fig_click_caliper, a.caliper),
                     (fig_subgroups, a.subgroups), (fig_selection, a.selection)):
        if not Path(need).exists():
            print(f"  skip {fn.__name__}: {need} missing")
            continue
        fn(a, out, plt)
        plt.close("all")
    print(f"-> {out}")


if __name__ == "__main__":
    main()

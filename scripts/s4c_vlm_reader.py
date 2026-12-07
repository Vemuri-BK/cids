"""S4c: VLM second reader (MedGemma 2) -- zero-shot pre-check on development data (train OOF + val). Test refused.

Question (frozen before any model call)
    Can a medical vision-language model, shown three subtraction MIPs with the candidate blobs outlined and numbered,
    tell which choice is the tumour better than the radiomics jury (B0_rad), using the IMAGE (not only the text)?

Patients: every patient with >= 2 candidates (K >= 2); K <= 1 patients keep the jury's answer (nothing to choose).
Options shown to the model (one character each):
    A        keep the current system's selection (the B0_rad subset)
    1..K     only blob j   (display numbers are a seeded random permutation per patient, so "1" is not "largest")
Text card per blob: volume (ml), mean / max enhancement relative to the brightest candidate. No jury score, no Dice.
Score: next-token probabilities over the allowed characters (renormalised); coverage = their raw total mass.
Conditions: full (3 MIPs + text) and blank (same text, three black images: control for "does it use the image?").

Policy (applied afterwards, CPU): switch to blob j* = argmax_j p_j only if p_j* - p_A >= tau, else keep A.
tau is chosen on the grid by mean Dice, cross-fitted on the S3k outer folds (train OOF); val uses tau from all train.

Frozen gate G (train OOF, all 1,080 patients, condition full), both needed to proceed to LoRA training:
    G1  patient-bootstrap 95% CI lower bound of mean Dice(agent) - Dice(jury) > 0   and   #Dice<0.1 not higher
    G2  image matters: CI lower bound of [Dice(agent_full) - Dice(agent_blank)] > 0
Reported: val; QC-flagged 10% subset; best-option top-1 accuracy; rescued / new failures; median coverage.

Model notes (MedGemma 2 card): transformers >= 5.15.0; thinking off (empty reasoning block pre-filled, --prefill); images before text; image token budget
    per image set with --max_soft_tokens (default 560); 4-bit is for the pre-check only (card: quantised weights
    may differ from BF16), paper numbers at BF16.

Steps
    --step render   CPU: 3 MIPs per K>=2 patient -> <out>/render/<split>/<cid>_{0,1,2}.png + options.csv
    --step score    GPU: model probabilities -> <out>/scores.csv  (resumable; --limit N for a smoke run)
    --step analyse  CPU: tau cross-fitting, gate -> summary.csv, per_patient.csv, gate.json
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import s3i_subset_jury as S  # noqa: E402
import s3j_selection_tradeoff as J  # noqa: E402
from cids.radiomics import RAD_ALL  # noqa: E402

REL2 = ["rel_seg_prob", "rel_ring_cnr"]
TAU_GRID = [round(x, 2) for x in np.arange(0.0, 1.0001, 0.05)] + [9.0]     # 9.0 = never switch
COLOURS = [(255, 60, 60), (60, 255, 60), (60, 200, 255), (255, 230, 40), (255, 80, 255)]
SIZE = 448
MARGIN_MM = 40
GATE = dict(G1="CI lower bound of mean Dice(agent) - Dice(jury) > 0 over 1,080 train OOF and #Dice<0.1 not higher",
            G2="CI lower bound of mean Dice(agent_full) - Dice(agent_blank) > 0 (the image is used)",
            policy="switch to argmax blob only if p_blob - p_keep >= tau; tau by mean Dice, cross-fitted on S3k folds",
            bootstrap=dict(n=5000, seed=0))
SYSTEM = ("You are an expert breast MRI radiologist checking the output of an automatic tumour segmentation system. "
          "Answer with a single character only.")


def seeded_perm(cid: str, K: int) -> np.ndarray:
    rng = np.random.default_rng(int(hashlib.md5(cid.encode()).hexdigest()[:8], 16))
    return rng.permutation(K)


# ----------------------------------------------------------------------------------------------
# rendering
# ----------------------------------------------------------------------------------------------
def _square(a: np.ndarray, fill=0) -> np.ndarray:
    h, w = a.shape
    s = max(h, w)
    out = np.full((s, s), fill, a.dtype)
    out[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = a
    return out


def crop_to_blobs(sub, fg, blobs, margin=MARGIN_MM):
    """Crop the volume to the box around all blobs + margin (1 mm voxels): keeps the breast, drops most of the
    heart / chest wall, which otherwise dominates the MIP brightness."""
    u = np.zeros(sub.shape, bool)
    for b in blobs:
        u |= b
    if not u.any():
        return sub, fg, blobs
    idx = np.argwhere(u)
    lo = np.maximum(idx.min(0) - margin, 0)
    hi = np.minimum(idx.max(0) + margin + 1, sub.shape)
    sl = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
    return sub[sl], fg[sl], [b[sl] for b in blobs]


def render_views(sub: np.ndarray, fg: np.ndarray, blobs: list, numbers: list, size: int = SIZE):
    """Three MIPs (one per axis) of the subtraction volume with blob outlines and numbers. Returns 3 PIL images."""
    from PIL import Image, ImageDraw, ImageFont
    from scipy import ndimage
    sub, fg, blobs = crop_to_blobs(sub, fg, blobs)
    vals = sub[fg] if fg.any() else sub.ravel()
    hi = float(np.percentile(vals, 99.5)) if vals.size else 1.0
    hi = hi if hi > 0 else 1.0
    try:
        font = ImageFont.load_default(size=22)
    except TypeError:
        font = ImageFont.load_default()
    ims = []
    for ax in range(3):
        mip = np.clip(sub.max(axis=ax), 0, hi) / hi
        fgp = fg.any(axis=ax)
        if fgp.any():
            r, c = np.where(fgp)
            r0, r1, c0, c1 = max(r.min() - 5, 0), r.max() + 6, max(c.min() - 5, 0), c.max() + 6
        else:
            r0, r1, c0, c1 = 0, mip.shape[0], 0, mip.shape[1]
        crop = lambda a: _square(np.rot90(a[r0:r1, c0:c1]))                          # noqa: E731
        g = (crop(mip) * 255).astype(np.uint8)
        scale = size / g.shape[0]
        im = Image.fromarray(g).resize((size, size), Image.BILINEAR).convert("RGB")
        px = np.array(im)
        labels = []
        for j, (b, n) in enumerate(zip(blobs, numbers)):
            m = crop(b.any(axis=ax).astype(np.uint8))
            if not m.any():
                continue
            mz = np.array(Image.fromarray(m * 255).resize((size, size), Image.NEAREST)) > 0
            edge = mz & ~ndimage.binary_erosion(mz, iterations=2)
            px[edge] = COLOURS[j % len(COLOURS)]
            rr, cc = np.where(mz)
            labels.append((n, j, int(cc.max()) + 4, max(int(rr.min()) - 22, 0)))
        im = Image.fromarray(px)
        d = ImageDraw.Draw(im)
        for n, j, x, y in labels:
            x = min(x, size - 18)
            d.text((x, y), str(n), fill=COLOURS[j % len(COLOURS)], font=font, stroke_width=2, stroke_fill=(0, 0, 0))
        d.text((6, 4), f"view {ax + 1}", fill=(200, 200, 200), font=font)
        ims.append(im)
        _ = scale
    return ims


def _ordinal(n):
    return {1: "strongest", 2: "2nd strongest", 3: "3rd strongest"}.get(n, f"{n}th strongest")


def blob_card(sub, blobs, numbers):
    """Text facts per blob (no labels, no jury scores). Enhancement as ranks among the candidates, because the cached
    pre/post images were scaled separately, so post - pre is only a relative enhancement map (it can be negative)."""
    rows = []
    for b, n in zip(blobs, numbers):
        v = sub[b] if b.any() else np.zeros(1)
        rows.append(dict(number=int(n), ml=float(b.sum()) / 1000.0, mean=float(v.mean()), peak=float(np.percentile(v, 95))))
    K = len(rows)
    rm = {r["number"]: i + 1 for i, r in enumerate(sorted(rows, key=lambda r: -r["mean"]))}
    rp = {r["number"]: i + 1 for i, r in enumerate(sorted(rows, key=lambda r: -r["peak"]))}
    lines = []
    for r in sorted(rows, key=lambda r: r["number"]):
        lines.append(f"Blob {r['number']}: volume {r['ml']:.2f} ml; mean enhancement {_ordinal(rm[r['number']])} of {K}; "
                     f"peak enhancement {_ordinal(rp[r['number']])} of {K}.")
    return "\n".join(lines)


def build_prompt(card: str, K: int, kept_numbers: list) -> str:
    kept = ", ".join(str(n) for n in sorted(kept_numbers)) or "none"
    opts = "\n".join([f"A = keep the current selection (blob{'s' if len(kept_numbers) != 1 else ''} {kept})"] +
                     [f"{n} = only blob {n} is the tumour" for n in range(1, K + 1)])
    return ("The three images are maximum intensity projections of the contrast-enhanced subtraction breast MRI "
            "(post-contrast minus pre-contrast) of one patient, seen from three orthogonal directions. "
            f"The segmentation system found {K} candidate regions, outlined in colour and numbered 1 to {K} "
            "(the same number in every view). Exactly one of them, or the current selection, is the primary tumour. "
            "Tumours are usually mass-like, irregular or rim-enhancing regions; thin linear bright structures are "
            "usually vessels, and diffuse patchy enhancement is usually normal background tissue.\n\n"
            f"Candidate facts:\n{card}\n\nWhich choice is correct?\n{opts}\n\nAnswer with one character.")


def step_render(a, out):
    from cids.data.cache import find_cache_root, load_case
    from cids.provenance import require_cases
    C = json.loads(Path(a.config).read_text())
    cols = list(C["finder_features"]) + RAD_ALL + REL2
    s3k = Path(a.s3k).expanduser()
    pp = pd.read_csv(s3k / "per_patient.csv")
    root = find_cache_root(str(Path(a.cache_root).expanduser()) if a.cache_root else "")
    sp = pd.read_csv(a.splits)
    rows = []
    for split, tab, cdir, cache_split in (("train_oof", "train_oof_table.csv", a.train_cases, "train"),
                                          ("val", "val_table.csv", a.val_cases, "val")):
        pats = [p for p in J.load_patients(s3k / tab, cols, C["forbidden_features"]) if p["K"] >= 2]
        paths = dict(require_cases(sp, root, cache_split))
        cd = Path(cdir).expanduser()
        cd = cd if any(cd.glob("*.npz")) else next(cd.rglob("*.npz")).parent
        q = pp[pp.split == split].set_index("cache_id")
        rdir = out / "render" / split; rdir.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        for i, p in enumerate(pats):
            cid = p["cid"]
            sub_s = q.loc[cid, "B0_rad_subset"]
            kept = [] if pd.isna(sub_s) or str(sub_s) == "" else [int(x) for x in str(sub_s).split("+")]
            perm = seeded_perm(cid, p["K"])
            numbers = [int(perm[j]) + 1 for j in range(p["K"])]            # display number of the j-th candidate
            dice_opt = {"A": S.dice_counts(p["tgt"], np.isin(p["k"], kept))}
            for j in range(p["K"]):
                dice_opt[str(numbers[j])] = S.dice_counts(p["tgt"], np.eye(p["K"], dtype=bool)[j])
            if abs(dice_opt["A"] - float(q.loc[cid, "B0_rad_dice"])) > 1e-9:
                raise SystemExit(f"{cid}: jury Dice does not reproduce S3k")
            done = all((rdir / f"{cid}_{v}.png").exists() for v in range(3))
            if not done or a.redo:
                img, _ = load_case(paths[cid])
                lab = np.load(cd / f"{cid}.npz")["lab"]
                sub = img[1] - img[0]
                fg = img[1] > 0
                blobs = [lab == int(k) for k in p["k"]]
                if any(not b.any() for b in blobs):
                    raise SystemExit(f"{cid}: a candidate label is missing from the component map")
                for v, im in enumerate(render_views(sub, fg, blobs, numbers)):
                    im.save(rdir / f"{cid}_{v}.png")
                card = blob_card(sub, blobs, numbers)
                (rdir / f"{cid}.txt").write_text(card)
            card = (rdir / f"{cid}.txt").read_text()
            kept_numbers = [numbers[j] for j in range(p["K"]) if int(p["k"][j]) in kept]
            rows.append(dict(split=split, cache_id=cid, K=p["K"], kept_numbers="+".join(map(str, kept_numbers)),
                             prompt=build_prompt(card, p["K"], kept_numbers),
                             **{f"dice_{o}": dice_opt.get(o, np.nan) for o in ["A", "1", "2", "3", "4", "5"]}))
            if (i + 1) % 50 == 0:
                print(f"render {split}: {i + 1}/{len(pats)} ({time.time() - t0:.0f} s)", flush=True)
        print(f"render {split}: {len(pats)} patients with K >= 2", flush=True)
    pd.DataFrame(rows).to_csv(out / "options.csv", index=False)
    print(f"-> {out / 'options.csv'}")


# ----------------------------------------------------------------------------------------------
# scoring
# ----------------------------------------------------------------------------------------------
def option_token_ids(tok, chars):
    ids = {}
    for c in chars:
        cand = set()
        for s in (c, " " + c):
            e = tok.encode(s, add_special_tokens=False)
            if len(e) == 1:
                cand.add(e[0])
        if not cand:
            raise SystemExit(f"no single token for option {c!r}")
        ids[c] = sorted(cand)
    return ids


def answer_position(seq, tok, allowed, ids):
    """Index of the answer token: the first generated token that is not whitespace, after any reasoning-channel block
    (Gemma 4 may open '<|channel>...<channel|>'). If that token is not an allowed option (the model starts a
    sentence instead), there is no answer: returns None, and the policy keeps the jury's choice."""
    allowed_ids = {i: c for c in allowed for i in ids[c]}
    in_channel = False
    for i, t in enumerate(seq):
        piece = tok.decode([t], skip_special_tokens=False)
        if "<|channel>" in piece:
            in_channel = True
            continue
        if "<channel|>" in piece:
            in_channel = False
            continue
        if in_channel or piece.strip() == "":
            continue
        return (i if t in allowed_ids else None), {}, 0.0
    return None, {}, 0.0


def step_score(a, out):
    import torch
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor
    opt = pd.read_csv(out / "options.csv")
    if a.limit:
        opt = opt.groupby("split").head(a.limit)
    f = out / "scores.csv"
    done = set(map(tuple, pd.read_csv(f)[["split", "cache_id", "condition"]].values)) if f.exists() else set()
    proc = AutoProcessor.from_pretrained(a.model)
    kw = dict(torch_dtype=torch.bfloat16, device_map={"": a.device})
    if a.quant == "4bit":
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForImageTextToText.from_pretrained(a.model, **kw).eval()
    ip = getattr(proc, "image_processor", None)
    if a.max_soft_tokens and ip is not None and hasattr(ip, "max_soft_tokens"):
        ip.max_soft_tokens = a.max_soft_tokens                     # MedGemma 2 card: 70/140/280/560/1120 per image
    print(f"image token budget per image: {getattr(ip, 'max_soft_tokens', 'n/a')}", flush=True)
    tok = proc.tokenizer
    ids = option_token_ids(tok, ["A", "1", "2", "3", "4", "5"])
    print(f"S4c score | model {a.model} ({a.quant}) on {a.device} | {len(opt)} patients x 2 conditions", flush=True)
    t0, n, shown = time.time(), 0, False
    for r in opt.itertuples():
        for cond in ("full", "blank"):
            if (r.split, r.cache_id, cond) in done:
                continue
            ims = [Image.open(out / "render" / r.split / f"{r.cache_id}_{v}.png").convert("RGB") for v in range(3)]
            if cond == "blank":
                ims = [Image.new("RGB", im.size) for im in ims]
            msgs = [{"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
                    {"role": "user", "content": [{"type": "image", "image": im} for im in ims] +
                                                [{"type": "text", "text": r.prompt}]}]
            text = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
            if a.prefill and not text.endswith(a.prefill):
                text += a.prefill                                          # empty thought block -> answer next
            if not shown:
                print("prompt ends with:", repr(text[-160:]), flush=True); shown = True
            inp = proc(text=text, images=ims, return_tensors="pt").to(a.device)
            allowed = ["A"] + [str(k) for k in range(1, int(r.K) + 1)]
            with torch.no_grad():
                g = model.generate(**inp, max_new_tokens=a.max_new_tokens, do_sample=False, output_logits=True,
                                   return_dict_in_generate=True)
            seq = g.sequences[0, inp["input_ids"].shape[1]:].tolist()
            found, _, _ = answer_position(seq, tok, allowed, ids)
            step = found                                                   # first non-space token, if it is an option
            mass, cov = {}, 0.0
            if step is not None:
                prob = torch.softmax(g.logits[step][0].float(), -1)
                mass = {c: float(prob[ids[c]].sum()) for c in allowed}
                cov = sum(mass.values())
            raw = tok.decode(seq, skip_special_tokens=False).replace("\n", " ")[:300]
            row = dict(split=r.split, cache_id=r.cache_id, condition=cond, coverage=cov,
                       answer_step=-1 if step is None else step, first_answer_token=-1 if found is None else found,
                       raw=raw,
                       **{f"p_{c}": (mass[c] / cov if (c in mass and cov > 0) else np.nan) for c in "A12345"})
            pd.DataFrame([row]).to_csv(f, mode="a", header=not f.exists(), index=False)
            n += 1
        if n and n % 50 == 0:
            print(f"scored {n} prompts ({(time.time() - t0) / n:.2f} s each)", flush=True)
    print(f"-> {f}")


# ----------------------------------------------------------------------------------------------
# analysis
# ----------------------------------------------------------------------------------------------
def policy_dice(df: pd.DataFrame, tau: float) -> np.ndarray:
    """df rows: one patient; columns p_A, p_1.., dice_A, dice_1.. -> Dice of the policy at tau."""
    P = df[[f"p_{c}" for c in "12345"]].to_numpy(float)
    D = df[[f"dice_{c}" for c in "12345"]].to_numpy(float)
    P = np.where(np.isnan(P), -np.inf, P)
    j = P.argmax(1)
    pj = P[np.arange(len(df)), j]
    switch = (pj - df.p_A.to_numpy(float)) >= tau
    return np.where(switch, D[np.arange(len(df)), j], df.dice_A.to_numpy(float))


def choose_tau(df):
    best = None
    for t in TAU_GRID:
        d = policy_dice(df, t).mean() if len(df) else 0.0
        if best is None or d > best[0] + 1e-12:
            best = (d, t)
    return best[1]


def crossfit(df, folds):
    out = np.zeros(len(df)); taus = {}
    f = df.cache_id.map(folds).to_numpy()
    for k in sorted(set(f)):
        t = choose_tau(df[f != k]); taus[int(k)] = t
        out[f == k] = policy_dice(df[f == k], t)
    return out, taus


def boot(d, n, seed):
    m, lo, hi, _ = S.paired_boot(d, np.zeros_like(d), n, seed)
    return m, lo, hi


def analyse(opt, sc, all_jury, folds, flagged, B=GATE["bootstrap"]):
    """opt: options.csv; sc: scores.csv; all_jury: {split: Series cid -> jury Dice for EVERY patient};
    folds: cid -> outer fold (train); flagged: {split: set of QC-flagged cids}. Returns (summary rows, pp, gate)."""
    res, pp, gate = [], [], {}
    for split in ("train_oof", "val"):
        o = opt[opt.split == split]
        if not len(o):
            continue
        dec = {}
        for cond in ("full", "blank"):
            s = sc[(sc.split == split) & (sc.condition == cond)]
            df = o.merge(s, on=["split", "cache_id"], how="inner")
            if len(df) != len(o):
                raise SystemExit(f"{split}/{cond}: scores for {len(df)} of {len(o)} patients")
            if split == "train_oof":
                d, taus = crossfit(df, folds)
            else:
                t_all = choose_tau(sc_train[cond]) if cond in sc_train else 9.0
                d, taus = policy_dice(df, t_all), {"all_train": t_all}
            if split == "train_oof":
                sc_train[cond] = df
            full = all_jury[split].copy()
            full.loc[df.cache_id.to_numpy()] = d
            dec[cond] = (full, taus, df)
        jury = all_jury[split]
        for name, idx in (("all", jury.index), ("QC-flagged", jury.index[jury.index.isin(flagged.get(split, set()))])):
            if not len(idx):
                continue
            j = jury.loc[idx].to_numpy()
            row = dict(split=split, subset=name, n=len(idx), dice_jury=j.mean(), fail01_jury=int((j < 0.1).sum()))
            for cond in ("full", "blank"):
                a_ = dec[cond][0].loc[idx].to_numpy()
                m, lo, hi = boot(a_ - j, B["n"], B["seed"])
                row.update({f"dice_{cond}": a_.mean(), f"diff_{cond}": m, f"ci_lo_{cond}": lo, f"ci_hi_{cond}": hi,
                            f"fail01_{cond}": int((a_ < 0.1).sum()),
                            f"rescued_{cond}": int(((j < 0.1) & (a_ >= 0.1)).sum()),
                            f"new_fail_{cond}": int(((j >= 0.1) & (a_ < 0.1)).sum()),
                            f"switched_{cond}": int((np.abs(a_ - j) > 1e-12).sum()), f"tau_{cond}": str(dec[cond][1])})
            fb = dec["full"][0].loc[idx].to_numpy() - dec["blank"][0].loc[idx].to_numpy()
            m, lo, hi = boot(fb, B["n"], B["seed"])
            row.update(full_minus_blank=m, ci_lo_full_minus_blank=lo, ci_hi_full_minus_blank=hi)
            df = dec["full"][2]; df = df[df.cache_id.isin(idx)]
            best = df[[f"dice_{c}" for c in "A12345"]].to_numpy(float)
            pa = df[[f"p_{c}" for c in "A12345"]].to_numpy(float)
            row.update(top1_best_option=float(np.mean(np.nanargmax(np.where(np.isnan(pa), -1, pa), 1) ==
                                                      np.nanargmax(np.where(np.isnan(best), -1, best), 1))),
                       median_coverage=float(df.coverage.median()))
            res.append(row)
            if split == "train_oof" and name == "all":
                gate = dict(G1=bool(row["ci_lo_full"] > 0 and row["fail01_full"] <= row["fail01_jury"]),
                            G2=bool(row["ci_lo_full_minus_blank"] > 0))
                gate["pass"] = bool(gate["G1"] and gate["G2"])
        for cid in jury.index:
            pp.append(dict(split=split, cache_id=cid, dice_jury=jury[cid], dice_full=dec["full"][0][cid],
                           dice_blank=dec["blank"][0][cid]))
    return res, pd.DataFrame(pp), gate


sc_train: dict = {}


def step_analyse(a, out):
    s3k = Path(a.s3k).expanduser()
    opt, sc = pd.read_csv(out / "options.csv"), pd.read_csv(out / "scores.csv")
    if a.limit:
        opt = opt[opt.cache_id.isin(sc.cache_id)]
    pp = pd.read_csv(s3k / "per_patient.csv")
    all_jury = {s: pp[pp.split == s].set_index("cache_id").B0_rad_dice for s in ("train_oof", "val")}
    folds = dict(pd.read_csv(s3k / "folds.csv").values)
    flagged = {}
    for split, f in (("train_oof", a.qc_train), ("val", a.qc_val)):
        if f:
            r = pd.read_csv(Path(f).expanduser()).set_index("cache_id")
            rk = r.risk_baseline.copy(); rk[r.is_empty == 1] = np.inf
            flagged[split] = set(rk.sort_values(ascending=False).index[:int(np.ceil(0.1 * len(r)))])
    sc_train.clear()
    res, ppo, gate = analyse(opt, sc, all_jury, folds, flagged)
    pd.DataFrame(res).to_csv(out / "summary.csv", index=False)
    ppo.to_csv(out / "per_patient.csv", index=False)
    gate.update(rule=GATE, quick_smoke_run=bool(a.limit))
    (out / "gate.json").write_text(json.dumps(gate, indent=1))
    pd.set_option("display.width", 250)
    cols = ["split", "subset", "n", "dice_jury", "dice_full", "ci_lo_full", "dice_blank", "full_minus_blank",
            "ci_lo_full_minus_blank", "fail01_jury", "fail01_full", "rescued_full", "new_fail_full", "switched_full",
            "top1_best_option", "median_coverage"]
    print(pd.DataFrame(res)[cols].round(4).to_string(index=False))
    tag = " (SMOKE RUN: not a decision)" if a.limit else ""
    print(f"\nGATE{tag}: G1={gate.get('G1')} G2={gate.get('G2')} -> {'PASS' if gate.get('pass') else 'FAIL'}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", required=True, choices=["render", "score", "analyse"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--s3k", default=str(ROOT / "outputs" / "s3k_radiomics"))
    ap.add_argument("--config", default=str(ROOT / "configs" / "s3i_subset_jury.json"))
    ap.add_argument("--splits", default=str(ROOT / "configs" / "splits.csv"))
    ap.add_argument("--cache_root", default="")
    ap.add_argument("--train_cases", default=str(ROOT / "outputs" / "s3g_oof_masks" / "cases"))
    ap.add_argument("--val_cases", default=str(ROOT / "outputs" / "s3f_jury_masks" / "s3f_jury" / "cases"))
    ap.add_argument("--qc_train", default=str(ROOT / "outputs" / "s3n_qc" / "train_oof_review.csv"))
    ap.add_argument("--qc_val", default=str(ROOT / "outputs" / "s3n_qc" / "val_review.csv"))
    ap.add_argument("--model", default="google/medgemma-2-E4B-it")
    ap.add_argument("--quant", default="4bit", choices=["4bit", "bf16"])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--max_new_tokens", type=int, default=16)
    ap.add_argument("--prefill", default="<|channel>thought\n<channel|>Answer:",
                    help="appended to the model turn: an empty reasoning block so the next token is the answer; "
                         "'' lets the model think (then raise --max_new_tokens to ~1024)")
    ap.add_argument("--max_soft_tokens", type=int, default=560, choices=[70, 140, 280, 560, 1120])
    ap.add_argument("--limit", type=int, default=0, help="smoke run: first N patients per split")
    ap.add_argument("--redo", action="store_true")
    a = ap.parse_args(argv)
    for p in (a.s3k, a.train_cases, a.val_cases):
        if "test" in Path(p).name.lower():
            raise SystemExit("refusing to read test data")
    out = Path(a.out).expanduser(); out.mkdir(parents=True, exist_ok=True)
    if not (out / "gate.rule.json").exists():
        (out / "gate.rule.json").write_text(json.dumps(GATE, indent=1))               # frozen before any scoring
    dict(render=step_render, score=step_score, analyse=step_analyse)[a.step](a, out)


if __name__ == "__main__":
    main()

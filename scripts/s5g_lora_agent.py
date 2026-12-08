"""S5g: MedGemma 2's help decision for each question type -- zero-shot, informed, or LoRA-trained on our own
patients (5 out-of-fold adapters). Writes decision files that S5f grades at equal clinician minutes.
Development data only (train OOF + val). Test refused. The segmentation pipeline is not touched: MedGemma only
reads tool outputs, its own weights stay frozen, and LoRA trains a small add-on (~1% extra weights).

Decision snapshot (what MedGemma sees at the moment it must decide), per patient x question:
    system: tools (segment, measure, click, caliper) [+ informed context]
    user: the clinician's question (mask / stage / size / volume, S5f)
    assistant: CALL segment_tumour()      user: TOOL RESULT segment_tumour: {qc_risk, qc_risk_percentile}
    assistant: CALL measure(auto)         user: TOOL RESULT measure: {volume_ml, longest_diameter_mm, n_lesions, side}
Choices scored (constrained): FINAL | CALL request_clinician_click() | CALL request_caliper_measurement()
Modes
    zeroshot   plain tool descriptions                    informed   + the S5b informed context
    lora       informed prompt + LoRA adapter trained on S5f labels (cheapest acceptable action):
               outer folds = S3k folds.csv; for fold k the adapter trains on the other four folds and scores fold k;
               val is scored by an adapter trained on all train patients. 'none' examples are down-sampled to the
               number of help examples (seeded). r=16, alpha=32, dropout 0.05, language-model attention projections, lr 1e-4,
               1 epoch, gradient accumulation 8, loss = SUM of target-token NLL (fixed before training; no tuning on held-out
               folds). (v1 used the token MEAN, which biased training towards the short 'FINAL' answer: smoke test
               collapsed to 'never ask'.)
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
import s5f_questions as F  # noqa: E402

CHOICES = ["FINAL", "CALL request_clinician_click()", "CALL request_caliper_measurement()"]
TARGET = dict(none="FINAL", click="CALL request_clinician_click()", caliper="CALL request_caliper_measurement()")
SIDE = {-1: "image left", 1: "image right", 0: "none"}
SYSTEM = (
    "You are a breast MRI reporting assistant. You cannot see the images; you must use tools.\n"
    "Tools:\n"
    "  segment_tumour() -> automatic tumour mask 'auto' with its quality-control risk (0 = reliable, 1 = likely wrong)\n"
    "  measure(mask_id) -> volume_ml, longest_diameter_mm, n_lesions, side of a mask\n"
    "  request_clinician_click() -> a radiologist clicks the tumour once and the mask is repaired (about 5 seconds "
    "of clinician time); it changes the mask, its volume and its diameter.\n"
    "  request_caliper_measurement() -> a radiologist measures the longest tumour diameter (about 30 seconds); "
    "it returns a diameter only (no mask, no volume).\n"
    "Clinician time is limited: ask for help only when it is likely to change the answer to the question asked.\n"
    "Reply with one line: CALL tool_name(arguments) or FINAL followed by the answer.\n")
INFORMED = ("Context: qc_risk is the estimated probability that the automatic mask is wrong; above about 0.5 the mask "
            "is often wrong (wrong region or missed tumour). Automatic diameters are typically within about +-10 mm "
            "of a radiologist's measurement, so a diameter within about 10 mm of 20 or 50 mm can change the T-stage. "
            "Clinician help is available for roughly 10% of patients.\n")
LORA = dict(r=16, alpha=32, dropout=0.05, targets=["q_proj", "k_proj", "v_proj", "o_proj"], lr=1e-4, epochs=1,
            accum=8, seed=0, none_ratio=1.0)


def snapshot(row, informed):
    """Messages up to the decision point for one patient x question (row of the S5f labels table + side)."""
    seg = dict(mask_id="auto", qc_risk=round(float(row.qc_risk), 3), qc_risk_percentile=round(100 * float(row.qc_rank), 1))
    meas = dict(mask_id="auto", volume_ml=round(float(row.vol_auto), 2), longest_diameter_mm=round(float(row.diam_auto), 1),
                n_lesions=int(row.n_lesions), side=SIDE.get(int(row.side), "none"))
    return [dict(role="system", text=SYSTEM + (INFORMED if informed else "")),
            dict(role="user", text=F.QUESTION_TEXT[row.question]),
            dict(role="assistant", text="CALL segment_tumour()"),
            dict(role="user", text=f"TOOL RESULT segment_tumour: {json.dumps(seg)}"),
            dict(role="assistant", text="CALL measure(auto)"),
            dict(role="user", text=f"TOOL RESULT measure: {json.dumps(meas)}")]


def training_set(lab, seed=LORA["seed"], none_ratio=LORA["none_ratio"]):
    """All help-labelled rows + a seeded sample of 'none' rows (none_ratio x the help count)."""
    help_rows = lab[lab.label != "none"]
    none_rows = lab[lab.label == "none"]
    k = min(len(none_rows), int(round(none_ratio * len(help_rows))))
    none_rows = none_rows.sample(n=k, random_state=seed) if k < len(none_rows) else none_rows
    return pd.concat([help_rows, none_rows]).sample(frac=1.0, random_state=seed)


def load_labels(a):
    lab = pd.read_csv(Path(a.s5f).expanduser() / "labels.csv")
    m = pd.read_csv(Path(a.s5a).expanduser() / "measures.csv")
    side = m[m["mask"] == "auto"].set_index(["split", "cache_id"]).side
    lab["side"] = side.reindex(pd.MultiIndex.from_arrays([lab.split, lab.cache_id])).fillna(0).to_numpy()
    if a.limit:
        keep = lab.drop_duplicates(["split", "cache_id"]).groupby("split").head(a.limit)[["split", "cache_id"]]
        lab = lab.merge(keep, on=["split", "cache_id"])
    return lab


# ----------------------------------------------------------------------------------------------
# GPU parts
# ----------------------------------------------------------------------------------------------
def score_rows(model, rows, informed, tag, f, t0=None):
    t0 = t0 or time.time()
    for i, r in enumerate(rows.itertuples(index=False)):
        lp = np.asarray(model.score(snapshot(r, informed), CHOICES), float)
        p = np.exp(lp - lp.max()); p /= p.sum()
        pd.DataFrame([dict(split=r.split, cache_id=r.cache_id, question=r.question, mode=tag, p_final=p[0],
                           p_click=p[1], p_caliper=p[2], label=r.label)]).to_csv(f, mode="a", header=not f.exists(),
                                                                                 index=False)
        if (i + 1) % 200 == 0:
            print(f"  {tag}: scored {i + 1}/{len(rows)} ({(time.time() - t0) / (i + 1):.2f} s each)", flush=True)


def lora_targets(model, names=LORA["targets"]):
    """Full names of plain nn.Linear attention projections of the LANGUAGE model only (the decision is text-only;
    the vision / audio towers use wrapped layers that LoRA cannot attach to and are not needed)."""
    import torch
    return [n for n, m in model.named_modules()
            if type(m) is torch.nn.Linear and n.split(".")[-1] in names
            and not any(t in n.lower() for t in ("vision", "audio", "image", "multi_modal_projector", "embed_"))]


def train_adapter(base_kwargs, rows, out_dir, a):
    """LoRA on the decision target (loss on the target tokens only). Returns a MedGemma-like scorer with the adapter."""
    import torch
    from peft import LoraConfig, get_peft_model
    import s5b_agent as S
    mg = S.MedGemma(**base_kwargs)
    torch.manual_seed(LORA["seed"])
    targets = lora_targets(mg.model)
    if not targets:
        raise SystemExit("no language-model attention projections found for LoRA")
    print(f"  LoRA on {len(targets)} language-model layers, e.g. {targets[0]}", flush=True)
    cfg = LoraConfig(r=LORA["r"], lora_alpha=LORA["alpha"], lora_dropout=LORA["dropout"],
                     target_modules=targets, bias="none")
    mg.model = get_peft_model(mg.model, cfg)
    if hasattr(mg.model, "enable_input_require_grads"):
        mg.model.enable_input_require_grads()
    try:
        mg.model.gradient_checkpointing_enable()
    except Exception:
        pass
    params = [p for p in mg.model.parameters() if p.requires_grad]
    print(f"  LoRA trainable parameters: {sum(p.numel() for p in params) / 1e6:.2f} M", flush=True)
    opt = torch.optim.AdamW(params, lr=LORA["lr"])
    tok = mg.proc.tokenizer
    mg.model.train()
    t0, step, run = time.time(), 0, 0.0
    for ep in range(LORA["epochs"]):
        for i, r in enumerate(rows.itertuples(index=False)):
            prompt = mg._prompt(snapshot(r, True))
            p_ids = tok(prompt, add_special_tokens=False).input_ids
            ids = tok(prompt + TARGET[r.label], add_special_tokens=False).input_ids
            x = torch.tensor([ids], device=mg.device)
            k_t = len(ids) - len(p_ids)                                   # target tokens
            # loss = SUM of the target tokens' negative log-likelihood (not the mean): every example's decision weighs
            # the same whatever the length of its answer ('FINAL' ~1-2 tokens vs 'CALL request_...()' ~8), and it
            # matches inference, which scores each choice by the SUM of its log-probabilities
            try:
                lg = mg.model(input_ids=x, token_type_ids=torch.zeros_like(x), use_cache=False,
                              logits_to_keep=k_t + 1).logits[0]
            except TypeError:
                lg = mg.model(input_ids=x, token_type_ids=torch.zeros_like(x), use_cache=False).logits[0, -(k_t + 1):]
            lp = torch.log_softmax(lg[:-1].float(), -1)
            tgt = x[0, len(p_ids):]
            loss = -lp.gather(1, tgt[:, None]).sum() / LORA["accum"]
            loss.backward()
            run += loss.item() * LORA["accum"]
            if (i + 1) % LORA["accum"] == 0:
                opt.step(); opt.zero_grad(); step += 1
                if step % 25 == 0:
                    print(f"  epoch {ep} step {step}: mean target NLL {run / (25 * LORA['accum']):.4f} "
                          f"({(time.time() - t0) / (i + 1):.2f} s per example)", flush=True)
                    run = 0.0
        opt.step(); opt.zero_grad()
    mg.model.eval()
    out_dir.mkdir(parents=True, exist_ok=True)
    mg.model.save_pretrained(str(out_dir))
    return mg


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["zeroshot", "informed", "lora"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--s5f", default=str(ROOT / "outputs" / "s5f_questions"))
    ap.add_argument("--s5a", default=str(ROOT / "outputs" / "s5a_answers"))
    ap.add_argument("--folds", default=str(ROOT / "outputs" / "s3k_radiomics" / "folds.csv"))
    ap.add_argument("--model", default="google/medgemma-2-E4B-it")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--quant", default="bf16", choices=["bf16", "4bit"])
    ap.add_argument("--limit", type=int, default=0, help="smoke run: first N patients per split")
    ap.add_argument("--folds_to_run", default="0,1,2,3,4,all", help="lora: which adapters to train (resume)")
    a = ap.parse_args(argv)
    out = Path(a.out).expanduser(); out.mkdir(parents=True, exist_ok=True)
    (out / f"rule_{a.mode}.json").write_text(json.dumps(dict(mode=a.mode, lora=LORA, choices=CHOICES, target=TARGET,
                                                             limit=a.limit), indent=1))
    lab = load_labels(a)
    f = out / f"decisions_{a.mode}.csv"
    done = set(map(tuple, pd.read_csv(f)[["split", "cache_id", "question"]].values)) if f.exists() else set()
    todo = lab[[(s, c, q) not in done for s, c, q in zip(lab.split, lab.cache_id, lab.question)]]
    base = dict(model_id=a.model, device=a.device, quant=a.quant, prefill="<|channel>thought\n<channel|>",
                max_new_tokens=8, max_soft_tokens=560)
    print(f"S5g | mode {a.mode} | {len(lab)} patient x question rows ({len(todo)} to score)", flush=True)
    if a.mode in ("zeroshot", "informed"):
        import s5b_agent as S
        mg = S.MedGemma(**base)
        score_rows(mg, todo, a.mode == "informed", a.mode, f)
    else:
        import torch
        folds = dict(pd.read_csv(Path(a.folds).expanduser()).values)
        tr = lab[lab.split == "train_oof"].copy()
        tr["fold"] = tr.cache_id.map(folds)
        for k in a.folds_to_run.split(","):
            if k == "all":
                train_rows, score_these = tr, todo[todo.split == "val"]
            else:
                k = int(k)
                train_rows = tr[tr.fold != k]
                score_these = todo[(todo.split == "train_oof") & todo.cache_id.map(folds).eq(k)]
            if not len(score_these):
                print(f"adapter {k}: nothing left to score", flush=True); continue
            ts = training_set(train_rows)
            print(f"adapter {k}: training on {len(ts)} examples "
                  f"({ts.label.value_counts().to_dict()}), scoring {len(score_these)}", flush=True)
            mg = train_adapter(base, ts, out / f"adapter_{k}", a)
            score_rows(mg, score_these, True, "lora", f)
            chk = pd.read_csv(f).merge(score_these[["split", "cache_id", "question"]], on=["split", "cache_id", "question"])
            print(f"adapter {k} sanity (mean probabilities by true label; 'help' labels should get higher P(help)):\n"
                  + chk.groupby("label")[["p_final", "p_click", "p_caliper"]].mean().round(3).to_string(), flush=True)
            del mg; torch.cuda.empty_cache()
    print(f"-> {f}")


if __name__ == "__main__":
    main()

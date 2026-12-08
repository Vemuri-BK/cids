"""S5b: MedGemma 2 clinical agent grounded by the CIDS cascade -- answers a clinician's questions about a breast
DCE-MRI by calling tools, and decides when to ask the clinician for one click. Development data only. Test refused.

Question asked for every patient (same wording):
    "Report the tumour: total volume (ml), longest diameter of the largest lesion (mm), imaging T-stage
     (T1/T2/T3 by size), whether it is multifocal, and its side (image left / image right)."

Tools (their outputs are the S5a measurements of the corresponding mask: real computations, looked up at call time)
    segment_tumour()             -> automatic Version 1 mask: mask_id 'auto', QC risk, QC risk percentile
    measure(mask_id)             -> volume_ml, longest_diameter_mm, n_lesions, side
    request_clinician_click()    -> one clinician click; Version 1 rescue mask (S5d v1_rescue) as mask_id 'click' (~5 s)
    request_caliper_measurement() -> a radiologist measures the longest diameter (expert-mask diameter; ~30 s)
Conditions
    tools        segment + measure + click + caliper (the agent decides WHETHER and WHICH help to ask for)
    tools_click  segment + measure + click only (Version 1-style help)
    tools_noclk  segment + measure only (fully automatic agent)
    tools_expert measure on the EXPERT mask only (upper bound: tests the agent's reasoning, not the masks)
    alone        no tools: three subtraction MIPs of the scan, answer from the image (VLM without grounding)
Protocol: constrained decoding. Each turn, MedGemma's log-probability of every VALID next action (CALL ... or FINAL)
is computed and the most likely is taken; the action probabilities are logged. FINAL is generated after the prefix
'FINAL {"volume_ml": ' and cut at the closing brace. Tool results return as the next user turn. Thinking off,
greedy, <= 8 steps. (Free-text tool calling was tried first: the model wrote long plans and never reached FINAL.)

Graded against the expert-mask answers (S5a 'expert' rows): T-stage accuracy, side, multifocal, volume CCC,
diameter MAE; faithfulness (numbers in FINAL equal the tool outputs); clicks requested. The agent's click decision is
compared with the S5e rule (Version 1 QC picks who, router picks click vs caliper) at the SAME number of helped
patients, and T-stage reasoning errors are counted
(FINAL stage != AJCC rule applied to the agent's own diameter).

Steps
    --step render   CPU: plain subtraction MIPs for the 'alone' condition (no outlines)
    --step run      GPU: --condition {tools,tools_noclk,tools_expert,alone} -> runs_<condition>.csv (resumable)
    --step grade    CPU: grades every finished condition -> grades.csv, agent_vs_rule.json
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import s5a_answers as A  # noqa: E402

QUESTION = ("Report the tumour for this breast DCE-MRI: total tumour volume (ml), longest diameter of the largest "
            "lesion (mm), imaging T-stage by size (T1, T2 or T3), whether it is multifocal (more than one lesion), "
            "and its side (image left or image right).")
FINAL_KEYS = ["volume_ml", "longest_diameter_mm", "t_stage", "multifocal", "side"]
SYSTEM_TOOLS = (
    "You are a breast MRI reporting assistant. You cannot see the images; you must use tools.\n"
    "Tools:\n"
    "  segment_tumour() -> automatic tumour mask 'auto' with its quality-control risk (0 = reliable, 1 = likely wrong)\n"
    "  measure(mask_id) -> volume_ml, longest_diameter_mm, n_lesions, side of a mask\n"
    "{click_tool}"
    "Reply with exactly one line per turn, either\n"
    "  CALL tool_name(arguments)\n"
    "or, when you have what you need,\n"
    "  FINAL {{\"volume_ml\": number, \"longest_diameter_mm\": number, \"t_stage\": \"T1|T2|T3|T0\", "
    "\"multifocal\": true|false, \"side\": \"image left|image right\"}}\n"
    "Use the AJCC size rule: T1 <= 20 mm, T2 > 20 and <= 50 mm, T3 > 50 mm; T0 if no tumour is found. "
    "Copy measured numbers exactly; never invent them. Do not explain; write only the one line.\n"
    "Example of a complete exchange (numbers are illustrative only):\n"
    "  you: CALL segment_tumour()\n"
    "  tool: TOOL RESULT segment_tumour: {{\"mask_id\": \"auto\", \"qc_risk\": 0.1}}\n"
    "  you: CALL measure(auto)\n"
    "  tool: TOOL RESULT measure: {{\"mask_id\": \"auto\", \"volume_ml\": 4.2, \"longest_diameter_mm\": 31.0, "
    "\"n_lesions\": 1, \"side\": \"image left\"}}\n"
    "  you: FINAL {{\"volume_ml\": 4.2, \"longest_diameter_mm\": 31.0, \"t_stage\": \"T2\", \"multifocal\": false, "
    "\"side\": \"image left\"}}")
CLICK_LINE = ("  request_clinician_click() -> a radiologist clicks the tumour once and the mask is repaired as 'click' "
              "(about 5 seconds of clinician time). Useful when the automatic mask may be on the wrong region or empty.\n")
CALIPER_LINE = ("  request_caliper_measurement() -> a radiologist measures the longest tumour diameter with a caliper "
                "(about 30 seconds). Useful when the tumour is found but its size is uncertain or close to a T-stage "
                "cut-off. It returns a diameter only (no mask, no volume).\n"
                "Clinician time is limited: ask for help only when it is likely to change the answer.\n")
INFORMED_LINES = ("Context: qc_risk is the estimated probability that the automatic mask is wrong; above about 0.5 the mask "
                  "is often wrong (wrong region or missed tumour). Automatic diameters are typically within about +-10 mm "
                  "of a radiologist's measurement, so a diameter within about 10 mm of 20 or 50 mm can change the T-stage. "
                  "Clinician help is available for roughly 10% of patients.\n")
SYSTEM_EXPERT = SYSTEM_TOOLS.replace("segment_tumour() -> automatic tumour mask 'auto' with its quality-control risk "
                                     "(0 = reliable, 1 = likely wrong)", "the reference tumour mask is 'expert'")
SYSTEM_ALONE = ("You are a breast MRI radiologist. The three images are maximum intensity projections of the "
                "contrast subtraction MRI from three directions (about 1 pixel per mm before resizing). "
                "Answer with one line: FINAL {\"volume_ml\": number, \"longest_diameter_mm\": number, "
                "\"t_stage\": \"T1|T2|T3|T0\", \"multifocal\": true|false, \"side\": \"image left|image right\"}. "
                "Use the AJCC size rule: T1 <= 20 mm, T2 <= 50 mm, T3 > 50 mm.")
MAX_STEPS = 8
SIDE_NAME = {-1: "image left", 1: "image right", 0: "none"}


# ----------------------------------------------------------------------------------------------
# tools (lookups of S5a measurements = the same computations, precomputed)
# ----------------------------------------------------------------------------------------------
class Toolbox:
    def __init__(self, meas_patient: pd.DataFrame, qc_risk: float, qc_pct: float, allow_click: bool,
                 expert_only: bool = False, allow_caliper: bool = False):
        self.m = {r["mask"]: r for _, r in meas_patient.iterrows()}
        self.qc_risk, self.qc_pct = qc_risk, qc_pct
        self.allow_click, self.expert_only, self.allow_caliper = allow_click, expert_only, allow_caliper
        self.available = {"expert"} if expert_only else set()
        self.clicked = self.calipered = False
        self.log = []

    def call(self, name, arg):
        if name == "segment_tumour" and not self.expert_only:
            self.available.add("auto")
            out = dict(mask_id="auto", qc_risk=round(self.qc_risk, 3), qc_risk_percentile=round(self.qc_pct, 1))
        elif name == "request_clinician_click" and self.allow_click:
            self.clicked = True; self.available.add("click")
            out = dict(mask_id="click", note="mask repaired from one clinician click")
        elif name == "request_caliper_measurement" and self.allow_caliper:
            self.calipered = True
            out = dict(caliper_longest_diameter_mm=round(float(self.m["expert"]["diameter_mm"]), 1),
                       note="radiologist caliper measurement of the largest lesion")
        elif name == "measure":
            mid = (arg or "").split("=", 1)[-1].strip().strip("'\"") or ("expert" if self.expert_only else "auto")
            if mid not in self.available:
                out = dict(error=f"unknown mask_id '{mid}'; available: {sorted(self.available)}")
            else:
                r = self.m[mid]
                out = dict(mask_id=mid, volume_ml=round(float(r["volume_ml"]), 2),
                           longest_diameter_mm=round(float(r["diameter_mm"]), 1), n_lesions=int(r["n_lesions"]),
                           side=SIDE_NAME[int(r["side"])])
        else:
            out = dict(error=f"tool '{name}' is not available")
        self.log.append(dict(tool=name, arg=arg, out=out))
        return out


CALL_RE = re.compile(r"CALL\s+([a-z_]+)\s*\(([^)]*)\)", re.I)
FINAL_RE = re.compile(r"FINAL\s*(\{.*\})", re.S)


def parse_turn(text):
    """('final', dict) | ('call', (name, arg)) | ('none', text)."""
    ms = list(FINAL_RE.finditer(text))
    m = ms[-1] if ms else None
    if m:
        raw = m.group(1)
        raw = raw[:raw.rfind("}") + 1]
        try:
            return "final", json.loads(raw)
        except Exception:
            try:
                return "final", json.loads(raw.replace("True", "true").replace("False", "false"))
            except Exception:
                return "none", text
    calls = list(CALL_RE.finditer(text))
    if calls:
        m = calls[-1]
        return "call", (m.group(1).lower(), m.group(2))
    return "none", text


def run_episode(generate, system, toolbox=None, images=None):
    """generate(messages, images) -> text. Returns dict(final, steps, transcript)."""
    msgs = [dict(role="system", text=system), dict(role="user", text=QUESTION)]
    for step in range(MAX_STEPS):
        out = generate(msgs, images)
        msgs.append(dict(role="assistant", text=out))
        kind, val = parse_turn(out)
        if kind == "final":
            return dict(final=val, steps=step + 1, transcript=msgs)
        if kind == "call" and toolbox is not None:
            res = toolbox.call(*val)
            msgs.append(dict(role="user", text=f"TOOL RESULT {val[0]}: {json.dumps(res)}"))
        else:
            msgs.append(dict(role="user", text="Reply with one line: CALL tool_name(arguments) or FINAL {...}."))
    return dict(final=None, steps=MAX_STEPS, transcript=msgs)


def valid_actions(tb):
    """Valid next actions given what the agent has already done (no repeats, only known masks)."""
    acts = []
    done = {t["tool"] for t in tb.log}
    measured = {str(t["out"].get("mask_id")) for t in tb.log if t["tool"] == "measure" and "volume_ml" in t["out"]}
    if not tb.expert_only and "segment_tumour" not in done:
        acts.append("CALL segment_tumour()")
    for mid in sorted(tb.available - measured):
        acts.append(f"CALL measure({mid})")
    if tb.allow_click and not tb.clicked and "auto" in tb.available:
        acts.append("CALL request_clinician_click()")
    if tb.allow_caliper and not tb.calipered and measured:
        acts.append("CALL request_caliper_measurement()")
    if measured:
        acts.append("FINAL")
    return acts


def run_episode_constrained(model, system, tb, max_steps=MAX_STEPS):
    """Constrained decoding: each turn the model's log-probability of every VALID action is computed and the most
    likely is taken (the model still decides; it cannot ramble or call an impossible tool). FINAL is then generated
    after the prefix 'FINAL {' and stops at the closing brace. Action probabilities are logged."""
    msgs = [dict(role="system", text=system), dict(role="user", text=QUESTION)]
    for step in range(max_steps):
        acts = valid_actions(tb)
        lp = np.asarray(model.score(msgs, acts), float)
        p = np.exp(lp - lp.max()); p /= p.sum()
        choice = acts[int(np.argmax(lp))]
        tb.log.append(dict(tool="_decision", arg="", out={a: round(float(q), 4) for a, q in zip(acts, p)}))
        if choice == "FINAL":
            body = model.complete(msgs, 'FINAL {"volume_ml": ', max_new=90, stop="}")
            body = body[:body.index("}") + 1] if "}" in body else body
            text = 'FINAL {"volume_ml": ' + body
            msgs.append(dict(role="assistant", text=text))
            kind, val = parse_turn(text if text.rstrip().endswith("}") else text + "}")
            return dict(final=val if kind == "final" else None, steps=step + 1, transcript=msgs)
        msgs.append(dict(role="assistant", text=choice))
        name, arg = CALL_RE.search(choice).groups()
        res = tb.call(name.lower(), arg)
        msgs.append(dict(role="user", text=f"TOOL RESULT {name}: {json.dumps(res)}"))
    return dict(final=None, steps=max_steps, transcript=msgs)


# ----------------------------------------------------------------------------------------------
# model wrapper
# ----------------------------------------------------------------------------------------------
class MedGemma:
    def __init__(self, model_id, device, quant, prefill, max_new_tokens, max_soft_tokens):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.torch, self.device, self.prefill, self.max_new = torch, device, prefill, max_new_tokens
        self.proc = AutoProcessor.from_pretrained(model_id)
        kw = dict(dtype=torch.bfloat16, device_map={"": device})
        if quant == "4bit":
            from transformers import BitsAndBytesConfig
            kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                           bnb_4bit_compute_dtype=torch.bfloat16)
        self.model = AutoModelForImageTextToText.from_pretrained(model_id, **kw).eval()
        ip = getattr(self.proc, "image_processor", None)
        if ip is not None and hasattr(ip, "max_soft_tokens"):
            ip.max_soft_tokens = max_soft_tokens

    def _prompt(self, msgs, images=None):
        chat = []
        for i, m in enumerate(msgs):
            content = [dict(type="text", text=m["text"])]
            if images and m["role"] == "user" and i == 1:
                content = [dict(type="image", image=im) for im in images] + content
            chat.append(dict(role=m["role"], content=content))
        text = self.proc.apply_chat_template(chat, add_generation_prompt=True, tokenize=False, enable_thinking=False)
        return text + self.prefill

    def score(self, msgs, candidates):
        """Sum of log-probabilities of each candidate continuation (text only). One forward pass per candidate,
        keeping only the logits of the candidate's own positions (the 262k-word vocabulary makes full logits big)."""
        torch, tok = self.torch, self.proc.tokenizer
        prompt = self._prompt(msgs)
        n0 = len(tok(prompt, add_special_tokens=False).input_ids)
        out = []
        for c in candidates:
            x = tok(prompt + c, add_special_tokens=False).input_ids
            k = len(x) - n0                                   # candidate tokens
            ids = torch.tensor([x], device=self.device)
            with torch.no_grad():
                try:
                    lg = self.model(input_ids=ids, logits_to_keep=k + 1).logits[0]
                except TypeError:
                    lg = self.model(input_ids=ids).logits[0, -(k + 1):]
            lp = torch.log_softmax(lg[:-1].float(), -1)          # positions predicting the k candidate tokens
            tgt = torch.tensor(x[n0:], device=lp.device)
            out.append(float(lp.gather(1, tgt[:, None]).sum()))
        return out

    def complete(self, msgs, prefix, max_new=90, stop="}", images=None):
        """Greedy continuation of the assistant turn after `prefix`, cut at the first `stop` (inclusive)."""
        text = self._prompt(msgs, images) + prefix
        inp = self.proc(text=text, images=images if images else None, return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            g = self.model.generate(**inp, max_new_tokens=max_new, do_sample=False)
        out = self.proc.tokenizer.decode(g[0, inp["input_ids"].shape[1]:], skip_special_tokens=True)
        return out[:out.index(stop) + 1] if stop in out else out

    def __call__(self, msgs, images=None):
        chat = []
        for i, m in enumerate(msgs):
            content = [dict(type="text", text=m["text"])]
            if images and m["role"] == "user" and i == 1:
                content = [dict(type="image", image=im) for im in images] + content
            chat.append(dict(role=m["role"], content=content))
        text = self.proc.apply_chat_template(chat, add_generation_prompt=True, tokenize=False, enable_thinking=False)
        text += self.prefill
        inp = self.proc(text=text, images=images if images else None, return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            g = self.model.generate(**inp, max_new_tokens=self.max_new, do_sample=False)
        return self.proc.tokenizer.decode(g[0, inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()


# ----------------------------------------------------------------------------------------------
# steps
# ----------------------------------------------------------------------------------------------
def load_inputs(a):
    m = pd.read_csv(Path(a.s5a).expanduser() / "measures.csv")
    m = m[m["mask"] != "click"]
    r = pd.read_csv(Path(a.s5d).expanduser() / "rescue_measures.csv")
    r = r[r["mask"] == "v1_rescue"].drop(columns=["tool2"], errors="ignore").assign(mask="click")
    m = pd.concat([m, r[m.columns]], ignore_index=True)
    qc = {}
    for split, f in (("train_oof", a.qc_train), ("val", a.qc_val)):
        r = pd.read_csv(Path(f).expanduser()).set_index("cache_id")
        risk = r.risk_baseline.astype(float).copy()
        risk[r.is_empty == 1] = 1.0
        pct = risk.rank(pct=True) * 100
        qc[split] = (risk, pct)
    return m, qc


def patients(m, a):
    ids = m[m["mask"] == "expert"][["split", "cache_id"]].drop_duplicates()
    if a.limit:
        ids = ids.groupby("split").head(a.limit)
    return list(ids.itertuples(index=False))


def step_render(a, out):
    from cids.data.cache import find_cache_root, load_case
    from cids.provenance import require_cases
    import s4c_vlm_reader as R
    root = find_cache_root(str(Path(a.cache_root).expanduser()) if a.cache_root else "")
    sp = pd.read_csv(a.splits)
    m = pd.read_csv(Path(a.s5a).expanduser() / "measures.csv")
    want = set(m.cache_id)
    for split, cs in (("train_oof", "train"), ("val", "val")):
        d = out / "render" / split; d.mkdir(parents=True, exist_ok=True)
        for i, (cid, path) in enumerate(require_cases(sp, root, cs)):
            if cid not in want or all((d / f"{cid}_{v}.png").exists() for v in range(3)):
                continue
            img, _ = load_case(path)
            for v, im in enumerate(R.render_views(img[1] - img[0], img[1] > 0, [], [])):
                im.save(d / f"{cid}_{v}.png")
            if (i + 1) % 100 == 0:
                print(f"render {split}: {i + 1}", flush=True)
    print("render done")


def step_run(a, out):
    from PIL import Image
    m, qc = load_inputs(a)
    f = out / f"runs_{a.condition}.csv"
    done = set(map(tuple, pd.read_csv(f)[["split", "cache_id"]].values)) if f.exists() else set()
    model = MedGemma(a.model, a.device, a.quant, a.prefill, a.max_new_tokens, a.max_soft_tokens)
    system = dict(tools=SYSTEM_TOOLS.format(click_tool=CLICK_LINE + CALIPER_LINE),
                  tools_informed=SYSTEM_TOOLS.format(click_tool=CLICK_LINE + CALIPER_LINE + INFORMED_LINES),
                  tools_click=SYSTEM_TOOLS.format(click_tool=CLICK_LINE), tools_noclk=SYSTEM_TOOLS.format(click_tool=""),
                  tools_expert=SYSTEM_EXPERT.format(click_tool=""), alone=SYSTEM_ALONE)[a.condition]
    todo = [p for p in patients(m, a) if (p.split, p.cache_id) not in done]
    print(f"S5b run | condition {a.condition} | {len(todo)} patients to do", flush=True)
    t0 = time.time()
    for i, p in enumerate(todo):
        mp = m[(m.split == p.split) & (m.cache_id == p.cache_id)]
        risk, pct = qc[p.split][0].get(p.cache_id, 0.0), qc[p.split][1].get(p.cache_id, 0.0)
        if a.condition == "alone":
            ims = [Image.open(out / "render" / p.split / f"{p.cache_id}_{v}.png").convert("RGB") for v in range(3)]
            msgs = [dict(role="system", text=system), dict(role="user", text=QUESTION)]
            body = model.complete(msgs, 'FINAL {"volume_ml": ', max_new=90, stop="}", images=ims)
            body = body[:body.index("}") + 1] if "}" in body else body
            text = 'FINAL {"volume_ml": ' + body
            kind, val = parse_turn(text if text.rstrip().endswith("}") else text + "}")
            ep, tb = dict(final=val if kind == "final" else None, steps=1,
                          transcript=msgs + [dict(role="assistant", text=text)]), None
        else:
            tb = Toolbox(mp, risk, pct, allow_click=(a.condition in ("tools", "tools_informed", "tools_click")),
                         expert_only=(a.condition == "tools_expert"),
                         allow_caliper=(a.condition in ("tools", "tools_informed")))
            ep = run_episode_constrained(model, system, tb)
        row = dict(split=p.split, cache_id=p.cache_id, condition=a.condition, steps=ep["steps"],
                   clicked=bool(tb.clicked) if tb else False, calipered=bool(tb.calipered) if tb else False,
                   final=json.dumps(ep["final"]),
                   tools=json.dumps(tb.log) if tb else "[]",
                   transcript=json.dumps([x["text"][:400] for x in ep["transcript"][2:]]))
        pd.DataFrame([row]).to_csv(f, mode="a", header=not f.exists(), index=False)
        if (i + 1) % 25 == 0:
            print(f"{i + 1}/{len(todo)} ({(time.time() - t0) / (i + 1):.1f} s per patient)", flush=True)
    print(f"-> {f}")


def _num(x):
    try:
        return float(re.findall(r"-?\d+\.?\d*", str(x))[0])
    except Exception:
        return np.nan


def grade_runs(runs, m):
    """Per patient: correctness of the agent's FINAL vs expert answers + faithfulness to the tool outputs."""
    e = m[m["mask"] == "expert"].set_index(["split", "cache_id"])
    rows = []
    for r in runs.itertuples(index=False):
        fin = json.loads(r.final) if isinstance(r.final, str) else None
        ex = e.loc[(r.split, r.cache_id)]
        if not isinstance(fin, dict):
            rows.append(dict(split=r.split, cache_id=r.cache_id, condition=r.condition, answered=False,
                             clicked=bool(r.clicked), calipered=bool(getattr(r, "calipered", False)))); continue
        vol, diam = _num(fin.get("volume_ml")), _num(fin.get("longest_diameter_mm"))
        ts = str(fin.get("t_stage", "")).upper().strip()
        side = str(fin.get("side", "")).lower()
        side_code = -1 if "left" in side else (1 if "right" in side else 0)
        mf = str(fin.get("multifocal", "")).lower() in ("true", "yes", "1")
        rule_ts = A.t_stage(diam, empty=not (diam > 0)) if np.isfinite(diam) else "?"
        tools = json.loads(r.tools) if isinstance(r.tools, str) else []
        meas = [t["out"] for t in tools if t["tool"] == "measure" and "volume_ml" in t["out"]]
        cal = [t["out"]["caliper_longest_diameter_mm"] for t in tools if t["tool"] == "request_caliper_measurement"
               and "caliper_longest_diameter_mm" in t["out"]]
        diam_ok = bool(meas) and np.isfinite(diam) and (abs(diam - meas[-1]["longest_diameter_mm"]) <= 0.1 + 1e-9
                                                        or any(abs(diam - c) <= 0.1 + 1e-9 for c in cal))
        faithful = (bool(meas) and np.isfinite(vol) and abs(vol - meas[-1]["volume_ml"]) <= 0.01 + 1e-9 and diam_ok)
        rows.append(dict(split=r.split, cache_id=r.cache_id, condition=r.condition, answered=True,
                         clicked=bool(r.clicked), calipered=bool(getattr(r, "calipered", False)), t_ok=(ts == ex.t_stage), side_ok=(side_code == int(ex.side)),
                         multi_ok=(mf == bool(ex.multifocal)), vol=vol, diam=diam, vol_true=ex.volume_ml,
                         diam_true=ex.diameter_mm, reasoning_error=(ts != rule_ts), faithful=faithful,
                         steps=r.steps))
    return pd.DataFrame(rows)


def summarise_grades(g):
    for c in ("t_ok", "side_ok", "multi_ok", "vol", "diam", "vol_true", "diam_true", "reasoning_error", "faithful",
              "steps", "calipered"):
        if c not in g:
            g[c] = np.nan
    out = []
    for (split, cond), x in g.groupby(["split", "condition"]):
        y = x[x.answered]
        out.append(dict(split=split, condition=cond, n=len(x), answered=float(x.answered.mean()),
                        t_stage_acc=float(x.t_ok.astype(float).fillna(0).mean()), side_acc=float(x.side_ok.astype(float).fillna(0).mean()),
                        multifocal_acc=float(x.multi_ok.astype(float).fillna(0).mean()),
                        volume_ccc=A.ccc(y.vol.fillna(0), y.vol_true) if len(y) else np.nan,
                        diameter_mae_mm=float(np.nanmean(np.abs(y.diam - y.diam_true))) if len(y) else np.nan,
                        reasoning_errors=int(y.reasoning_error.sum()), faithful=float(y.faithful.mean()) if len(y) else np.nan,
                        clicks=int(x.clicked.sum()), calipers=int(x.calipered.fillna(False).astype(bool).sum())
                        if "calipered" in x else 0,
                        clinician_min=float((5 * x.clicked.sum() + 30 * (x.calipered.fillna(False).astype(bool).sum()
                                                                          if "calipered" in x else 0)) / 60),
                        mean_steps=float(y.steps.mean())))
    return pd.DataFrame(out)


def agent_vs_rule(g, m5a, mres, qc_csvs, condition="tools"):
    """Agent ('tools' condition) vs the S5e rule at the SAME number of helped patients N = clicks + calipers:
    Version 1 QC picks the top N, the router picks click vs caliper; also all-click and all-caliper for the same N."""
    import s5e_routing as R
    res = {}
    x = g[g.condition == condition]
    for split, f in qc_csvs.items():
        xs = x[x.split == split]
        if not len(xs):
            continue
        t = R.table(m5a[(m5a.split == split) & m5a.cache_id.isin(xs.cache_id)],
                    mres[(mres.split == split) & mres.cache_id.isin(xs.cache_id)])
        order = A.qc_order(f, t.index)
        ncl, nca = int(xs.clicked.sum()), int(xs.calipered.fillna(False).astype(bool).sum())
        n = ncl + nca
        out = dict(n=len(xs), agent_clicks=ncl, agent_calipers=nca, agent_t_acc=float(xs.t_ok.astype(float).fillna(0).mean()),
                   agent_minutes=(5 * ncl + 30 * nca) / 60)
        for pol in ("routed", "all_click", "all_caliper"):
            ok, sec, _ = R.policy_vec(t, order, n, pol)
            out[f"{pol}_t_acc"], out[f"{pol}_minutes"] = float(ok.mean()), float(sec.sum() / 60)
            # EXPLORATORY: same clinician MINUTES as the agent used
            out[f"{pol}_t_acc_equal_minutes"] = R.acc_at_minutes(R.minutes_curve(t, order, pol), out["agent_minutes"])
        res[split] = out
    return res


RANK_RULE = dict(
    idea="agent as ranker: help the patients with the highest P(help) = P(click) + P(caliper) at the agent's first "
         "decision where FINAL was available; help type = the agent's preferred one (click if P(click) >= P(caliper))",
    compare="Version 1 QC ranking + S5e router at the same number of helped patients, and at equal clinician minutes",
    claim="R_rank (reported with CI): at 10%, agent-ranked T-stage accuracy >= QC-routed - 0.005",
    auc="AUC of P(help) and of QC risk for 'automatic T-stage wrong' (patient bootstrap CI of the difference)",
    bootstrap=dict(n=5000, seed=0))


def decision_probs(runs):
    """Per patient: P(click), P(caliper), P(FINAL) at the first decision where FINAL was offered."""
    rows = []
    for r in runs.itertuples(index=False):
        log = json.loads(r.tools) if isinstance(r.tools, str) else []
        d = next((t["out"] for t in log if t["tool"] == "_decision" and "FINAL" in t["out"]), None)
        if d is None:
            continue
        pc = d.get("CALL request_clinician_click()", 0.0); pk = d.get("CALL request_caliper_measurement()", 0.0)
        rows.append(dict(split=r.split, cache_id=r.cache_id, p_click=pc, p_caliper=pk, p_final=d.get("FINAL", 0.0),
                         p_help=pc + pk))
    return pd.DataFrame(rows)


def _auc(score, y):
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y, int)
    return float(roc_auc_score(y, score)) if 0 < y.sum() < len(y) else np.nan


def ranker_analysis(runs, m5a, mres, qc_csvs, B=RANK_RULE["bootstrap"]):
    import s5e_routing as R
    dp = decision_probs(runs)
    res, curves = {}, []
    for split, f in qc_csvs.items():
        d = dp[dp.split == split].set_index("cache_id")
        if not len(d):
            continue
        t = R.table(m5a[(m5a.split == split) & m5a.cache_id.isin(d.index)],
                    mres[(mres.split == split) & mres.cache_id.isin(d.index)])
        d = d.reindex(t.index)
        agent_order = d.p_help.sort_values(ascending=False, kind="mergesort").index
        qc_order = A.qc_order(f, t.index)
        agent_type = np.where(d.p_click.to_numpy() >= d.p_caliper.to_numpy(), "click", "caliper")

        def agent_vec(n):
            rev = pd.Series(False, index=t.index); rev[agent_order[:n]] = True
            r_ = rev.to_numpy()
            act = np.where(r_, agent_type, "none")
            ok = np.where(act == "click", t.ok_click, np.where(act == "caliper", True, t.ok_auto)).astype(float)
            sec = np.where(act == "click", R.COST["click"], np.where(act == "caliper", R.COST["caliper"], 0.0))
            return ok, sec

        for b in A.BUDGETS:
            n = int(np.ceil(b * len(t)))
            ok_a, sec_a = agent_vec(n)
            ok_q, sec_q, _ = R.policy_vec(t, qc_order, n, "routed")
            curves += [dict(split=split, policy="agent_ranked", budget=b, t_stage_acc=ok_a.mean(), minutes=sec_a.sum() / 60),
                       dict(split=split, policy="qc_routed", budget=b, t_stage_acc=ok_q.mean(), minutes=sec_q.sum() / 60)]
        n10 = int(np.ceil(0.10 * len(t)))
        ok_a, sec_a = agent_vec(n10)
        ok_q, sec_q, _ = R.policy_vec(t, qc_order, n10, "routed")
        rng = np.random.default_rng(B["seed"])
        idx = rng.integers(0, len(t), (B["n"], len(t)))
        dd = ok_a - ok_q
        bs = dd[idx].mean(1)
        wrong = ~t.ok_auto.to_numpy()
        qc_risk = pd.read_csv(Path(f).expanduser()).set_index("cache_id").risk_baseline.reindex(t.index).to_numpy(float)
        qc_risk = np.nan_to_num(qc_risk, nan=0.0, posinf=1e6, neginf=-1e6)     # empty masks are stored as +inf
        ph = np.nan_to_num(d.p_help.to_numpy(float), nan=0.0)
        aucs = [(_auc(ph[i], wrong[i]) - _auc(qc_risk[i], wrong[i])) for i in idx[:1000]]
        res[split] = dict(
            n=len(t), median_p_help=float(np.median(ph)), max_p_help=float(np.max(ph)),
            agent_prefers_caliper=float((agent_type == "caliper").mean()),
            at10=dict(agent_ranked=float(ok_a.mean()), agent_minutes=float(sec_a.sum() / 60),
                      qc_routed=float(ok_q.mean()), qc_minutes=float(sec_q.sum() / 60),
                      diff=float(dd.mean()), ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                      R_rank_holds=bool(dd.mean() >= -0.005),
                      agent_ranked_equal_minutes_qc_routed=R.acc_at_minutes(R.minutes_curve(t, qc_order, "routed"),
                                                                            float(sec_a.sum() / 60))),
            auc_wrong_stage=dict(agent_p_help=_auc(ph, wrong), qc_risk=_auc(qc_risk, wrong),
                                 diff_ci95=[float(np.nanpercentile(aucs, 2.5)), float(np.nanpercentile(aucs, 97.5))]))
    return res, pd.DataFrame(curves)


def step_grade(a, out):
    m, _ = load_inputs(a)
    runs = [pd.read_csv(f) for f in sorted(out.glob("runs_*.csv"))]
    if not runs:
        raise SystemExit("no runs_*.csv yet")
    g = grade_runs(pd.concat(runs), m)
    g.to_csv(out / "grades_per_patient.csv", index=False)
    s = summarise_grades(g)
    s.to_csv(out / "grades.csv", index=False)
    m5a = pd.read_csv(Path(a.s5a).expanduser() / "measures.csv")
    mres = pd.read_csv(Path(a.s5d).expanduser() / "rescue_measures.csv")
    vr = {c: agent_vs_rule(g, m5a, mres, {"train_oof": a.qc_train, "val": a.qc_val}, condition=c)
          for c in ("tools", "tools_informed") if c in set(g.condition)}
    (out / "agent_vs_rule.json").write_text(json.dumps(vr, indent=1))
    rk_runs = pd.concat(runs)
    rk_runs = rk_runs[rk_runs.condition.isin(["tools", "tools_informed"])]
    rk = {}
    if len(rk_runs):
        if not (out / "ranker_rule.json").exists():
            (out / "ranker_rule.json").write_text(json.dumps(RANK_RULE, indent=1))
        for cond, x in rk_runs.groupby("condition"):
            r_, cur = ranker_analysis(x, m5a, mres, {"train_oof": a.qc_train, "val": a.qc_val})
            rk[cond] = r_
            cur.to_csv(out / f"ranker_curves_{cond}.csv", index=False)
        (out / "ranker.json").write_text(json.dumps(rk, indent=1, default=float))
    pd.set_option("display.width", 250)
    print(s.round(3).to_string(index=False))
    print("\nagent vs S5e rule at the same number of helped patients:", json.dumps(vr, indent=1))
    if rk:
        print("\nAGENT AS RANKER (help the patients with the highest P(help)):", json.dumps(rk, indent=1, default=float))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", required=True, choices=["render", "run", "grade"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--condition", default="tools", choices=["tools", "tools_informed", "tools_click", "tools_noclk", "tools_expert", "alone"])
    ap.add_argument("--s5a", default=str(ROOT / "outputs" / "s5a_answers"))
    ap.add_argument("--s5d", default=str(ROOT / "outputs" / "s5d_rescue"))
    ap.add_argument("--qc_train", default=str(ROOT / "outputs" / "s3n_qc" / "train_oof_review.csv"))
    ap.add_argument("--qc_val", default=str(ROOT / "outputs" / "s3n_qc" / "val_review.csv"))
    ap.add_argument("--cache_root", default="")
    ap.add_argument("--splits", default=str(ROOT / "configs" / "splits.csv"))
    ap.add_argument("--model", default="google/medgemma-2-E4B-it")
    ap.add_argument("--quant", default="bf16", choices=["4bit", "bf16"])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--prefill", default="<|channel>thought\n<channel|>")
    ap.add_argument("--max_new_tokens", type=int, default=320)
    ap.add_argument("--max_soft_tokens", type=int, default=560)
    ap.add_argument("--limit", type=int, default=0, help="first N patients per split (smoke run)")
    a = ap.parse_args(argv)
    out = Path(a.out).expanduser(); out.mkdir(parents=True, exist_ok=True)
    dict(render=step_render, run=step_run, grade=step_grade)[a.step](a, out)


if __name__ == "__main__":
    main()

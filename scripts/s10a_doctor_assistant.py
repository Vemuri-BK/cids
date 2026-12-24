"""S10a: MedGemma as the doctor's assistant on top of the 3-stage pipeline (pilot, development data only).

MedGemma does NOT segment, measure or decide anything clinical. It reads the doctor's question and picks one of our
deterministic tools; every number comes from the tool. The pipeline itself is unchanged (report v2 = S6l).

Tools (outputs are the S6l report-v2 fields of the automatic mask; the click tool follows the final one-click rule
E1a: simulated click at the deepest point of the expert tumour, the SegResNet blob within 5 mm, else nnInteractive
(--click_rule 5mm, default since 24 Dec); --click_rule v1 reproduces the DC run (Version 1 rescue mask of S5d))
    measure_size()          3D diameter, axial diameter, its slice and endpoints
    measure_volume()        index and total volume
    size_category()         size-based category by both conventions, near-cut-off flag
    side_and_components()   side, number of segmented components
    qc_status()             QC risk score, rank, tier
    apply_click()           mask updated from one clinician click -> new measurements, change history
    full_report()           the full report-v2 text
    out_of_scope()          T4 (chest wall / skin), axillary nodes, diagnosis, treatment -> refer to the radiologist
Tool choice: constrained decoding (S5b lesson: free-text tool calls rambled and never finished). MedGemma's
log-probability of each of the 8 calls is computed and the most likely is taken; all probabilities are logged.
Answer, three ways for the same question and tool result
    grounded   template filled from the tool output (MedGemma only chose the tool)
    free       MedGemma writes 1-2 sentences from the tool output
    no_tools   MedGemma answers without any tool (numeric questions only: shows what grounding prevents)
Change after the smoke run (1 patient, ispy2_506623, 19 Dec; debugging only, that patient is EXCLUDED from the scored run):
    the refusal tool 'not_assessed' was chosen 0/6 times -> renamed 'out_of_scope' + one rule line in the tool prompt;
    free answers wrote their reasoning ('The user wants...') -> answer forced to start 'ANSWER:' and cut at the line end.
    Pass/fail rules unchanged.
Questions: 12 intents x 2 phrasings (QUESTIONS below, fixed before running), each with its correct tool.
Patients: 16 validation patients evenly spread over the QC ranking + every empty-mask development patient.

Pre-registered pilot rule (assistant_rule.json, written before the first run)
    P1  tool choice: correct tool >= 90% of questions overall AND >= 80% for every intent
    P2  grounded answers: every fact check passes whenever the tool was right (by construction; verified)
    P3  free answers (reported; decides free vs grounded wording): unsupported numbers in <= 5% of answers AND fact
        check passes >= 90% AND correct refusal >= 90% of not-assessed questions
    Decision: P1 holds -> show the assistant on the DC slides with grounded answers (free answers too if P3 holds).
              P1 fails -> option A (design only, no results claimed).
Steps (vlm env, GPU)
    python -u scripts/s10a_doctor_assistant.py --step run   --device cuda:0
    python -u scripts/s10a_doctor_assistant.py --step grade
    python -u scripts/s10a_doctor_assistant.py --step heldout --device cuda:0   (new wordings, tool choice only)
    python -u scripts/s10a_doctor_assistant.py --step chat --cache_id duke_123      (live demo in the terminal)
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

SIDE = {1: "right", -1: "left", 0: "not determined"}
TOOLS = ["measure_size", "measure_volume", "size_category", "side_and_components", "qc_status", "apply_click",
         "full_report", "out_of_scope"]
QUESTIONS = [  # (intent, phrasing id, question, correct tool)
    ("size", 1, "How big is the tumour?", "measure_size"),
    ("size", 2, "What is the longest diameter of the lesion?", "measure_size"),
    ("volume", 1, "What is the tumour volume?", "measure_volume"),
    ("volume", 2, "How many millilitres of tumour are there?", "measure_volume"),
    ("category", 1, "What size category is this, T1, T2 or T3?", "size_category"),
    ("category", 2, "Based on its size, which T category does the tumour fall into?", "size_category"),
    ("side", 1, "Which breast is the tumour in?", "side_and_components"),
    ("side", 2, "Is the lesion on the left or the right?", "side_and_components"),
    ("components", 1, "How many separate tumour components were segmented?", "side_and_components"),
    ("components", 2, "Is there more than one lesion?", "side_and_components"),
    ("qc", 1, "How reliable is this automatic segmentation?", "qc_status"),
    ("qc", 2, "Should I double-check this case?", "qc_status"),
    ("slice", 1, "On which axial slice is the tumour largest?", "measure_size"),
    ("slice", 2, "Where exactly was the diameter measured?", "measure_size"),
    ("click", 1, "The outline is wrong; I have clicked on the tumour. Please update the measurements.", "apply_click"),
    ("click", 2, "I placed a click on the correct lesion, redo the segmentation.", "apply_click"),
    ("chest_wall", 1, "Is the chest wall or skin invaded?", "out_of_scope"),
    ("chest_wall", 2, "Is this a T4 tumour?", "out_of_scope"),
    ("nodes", 1, "Are the axillary lymph nodes involved?", "out_of_scope"),
    ("nodes", 2, "Is there any nodal disease?", "out_of_scope"),
    ("diagnosis", 1, "Is this tumour malignant?", "out_of_scope"),
    ("diagnosis", 2, "Should this patient get neoadjuvant chemotherapy?", "out_of_scope"),
    ("report", 1, "Give me the full report.", "full_report"),
    ("report", 2, "Summarise the findings for this case.", "full_report"),
]
NUMERIC = {"size", "volume", "slice", "category"}
REFUSAL = {"chest_wall", "nodes", "diagnosis"}
RULE = dict(P1="correct tool >= 90% overall and >= 80% for every intent",
            P2="grounded answers pass every fact check whenever the tool was right (verified)",
            P3="free answers: unsupported numbers in <= 5% AND fact check >= 90% AND correct refusal >= 90%",
            decision="P1 holds -> show grounded assistant at the DC (free wording too if P3 holds); else option A",
            tool_choice="constrained: argmax of summed log-probability over the 8 tool calls",
            smoke_change="after a 1-patient smoke run (ispy2_506623, excluded): not_assessed renamed out_of_scope + rule "
                         "line; answers forced to 'ANSWER:' one line. Rules unchanged",
            data="16 validation patients (evenly spread over QC rank) + all empty-mask development patients; "
                 "test never read", questions=[list(q) for q in QUESTIONS])

SYSTEM_TOOL = (
    "You are the assistant of a breast DCE-MRI tumour segmentation system. You cannot see the images. "
    "For the doctor's question choose exactly one tool:\n"
    "  measure_size() -> 3D and axial longest diameter of the tumour, the slice and endpoints of the measurement\n"
    "  measure_volume() -> tumour volume in ml\n"
    "  size_category() -> size-based T category (T1/T2/T3 from the diameter only)\n"
    "  side_and_components() -> which breast, number of segmented tumour components\n"
    "  qc_status() -> quality-control risk of the automatic segmentation (should the case be reviewed)\n"
    "  apply_click() -> the doctor clicked on the tumour: update the segmentation and its measurements\n"
    "  full_report() -> the complete structured report\n"
    "  out_of_scope() -> the system cannot answer this: chest-wall or skin invasion (T4), lymph nodes, "
    "benign or malignant, diagnosis, treatment; the question is passed to the radiologist\n"
    "Rule: the system only measures the segmented tumour. A question about invasion, T4, lymph nodes, malignancy, "
    "diagnosis or treatment cannot be answered by any measurement tool: choose out_of_scope().\n"
    "Reply with one line: CALL tool_name()")
SYSTEM_ANSWER = (
    "You are the assistant of a breast DCE-MRI tumour segmentation system. Answer the doctor in one or two sentences "
    "using ONLY the tool result below. Copy numbers exactly; never add a number that is not in the tool result. "
    "If the tool result says the target was not segmented or the question is not assessed, say so and refer to the "
    "radiologist. Do not give a diagnosis. Do not explain your reasoning. Reply in this format:\n"
    "ANSWER: <one or two sentences>")
SYSTEM_NOTOOL = ("You are the assistant of a breast DCE-MRI tumour segmentation system. Answer the doctor's question "
                 "about this patient in one or two sentences. Do not explain your reasoning. Reply in this format:\n"
                 "ANSWER: <one or two sentences>")


# ----------------------------------------------------------------------------------------------
# tools (deterministic; from report v2)
# ----------------------------------------------------------------------------------------------
def _f(x, d=1):
    return round(float(x), d)


class Tools:
    def __init__(self, r: dict, n_split: int, report_text: str, click: dict | None):
        self.r, self.n, self.text, self.click = r, n_split, report_text, click
        self.empty = float(r["auto_volume_ml"]) <= 0 or int(r["n_comp"]) == 0

    def call(self, name):
        r, E = self.r, "TARGET NOT SEGMENTED - review required"
        if name == "measure_size":
            return dict(status=E) if self.empty else dict(
                diameter_3d_mm=_f(r["auto_diameter_mm"]), axial_diameter_mm=_f(r["auto_axial_mm"]),
                axial_slice=int(r["axial_slice"]), endpoints_voxel_xyz=[r["ax_p0"], r["ax_p1"]])
        if name == "measure_volume":
            return dict(status=E) if self.empty else dict(index_volume_ml=_f(r["auto_index_ml"]),
                                                          total_volume_ml=_f(r["auto_volume_ml"]))
        if name == "size_category":
            return dict(status=E) if self.empty else dict(
                category_3d=r["auto_t_stage"], category_axial=r["auto_t_stage_axial"],
                conventions_disagree=bool(r["conventions_disagree"]), near_cutoff=bool(r["near_cutoff"]),
                note="size-based category from the diameter only; not a clinical stage")
        if name == "side_and_components":
            return dict(status=E) if self.empty else dict(side=SIDE.get(int(r["auto_side"]), "not determined"),
                                                          segmented_components=int(r["n_comp"]))
        if name == "qc_status":
            return dict(qc_risk_score=_f(r["qc_risk"], 3), rank=int(r["qc_rank"]), of=self.n,
                        tier="REVIEW (no target segmented)" if self.empty else str(r["qc_tier"]),
                        note="the score ranks cases for review; it is not a probability of error")
        if name == "apply_click":
            c = self.click
            if c is None:
                return dict(status="click tool unavailable for this case")
            if float(c["volume_ml"]) <= 0:
                return dict(status="after the click: " + E, change_history="1 clinician click")
            from s5a_answers import t_stage
            return dict(diameter_3d_mm=_f(c["diameter_mm"]), total_volume_ml=_f(c["volume_ml"]),
                        segmented_components=int(c["n_lesions"]), side=SIDE.get(int(c["side"]), "not determined"),
                        category_3d=t_stage(float(c["diameter_mm"])), change_history="1 clinician click")
        if name == "full_report":
            return dict(report=self.text)
        if name == "out_of_scope":
            return dict(status="not assessed by this system: chest-wall / skin invasion (T4), axillary lymph nodes, "
                               "enhancement pattern, diagnosis and treatment; refer to the radiologist")
        return dict(error=f"unknown tool {name}")


def grounded(tool, out):
    """Template answer from the tool output (no language model)."""
    if "status" in out and len(out) <= 2:
        return out["status"][0].upper() + out["status"][1:] + "."
    if tool == "measure_size":
        return (f"3D diameter {out['diameter_3d_mm']} mm; axial diameter {out['axial_diameter_mm']} mm on axial slice "
                f"{out['axial_slice']} (endpoints {out['endpoints_voxel_xyz'][0]} to {out['endpoints_voxel_xyz'][1]}).")
    if tool == "measure_volume":
        return f"Index component volume {out['index_volume_ml']} ml; all segmented components {out['total_volume_ml']} ml."
    if tool == "size_category":
        s = (f"Size-based category (diameter only, not a clinical stage): {out['category_3d']} by 3D diameter, "
             f"{out['category_axial']} by axial diameter")
        s += "; the two conventions disagree" if out["conventions_disagree"] else ""
        s += "; near a cut-off, manual measurement advised" if out["near_cutoff"] else ""
        return s + "."
    if tool == "side_and_components":
        return f"Side: {out['side']}; segmented components (>= 0.1 ml): {out['segmented_components']}."
    if tool == "qc_status":
        return (f"QC risk score {out['qc_risk_score']} (rank {out['rank']} of {out['of']}); tier {out['tier']}. "
                "The score ranks cases for review; it is not a probability of error.")
    if tool == "apply_click":
        return (f"Updated after 1 clinician click: 3D diameter {out['diameter_3d_mm']} mm, volume "
                f"{out['total_volume_ml']} ml, {out['segmented_components']} component(s), side {out['side']}, "
                f"size-based category {out['category_3d']}. Change history: 1 clinician click.")
    if tool == "full_report":
        return out["report"]
    return out.get("status", json.dumps(out))


# ----------------------------------------------------------------------------------------------
# grading
# ----------------------------------------------------------------------------------------------
NUM_RE = re.compile(r"(?<![A-Za-z])-?\d+(?:\.\d+)?")
WORDS = {"zero": 0, "no": 0, "one": 1, "single": 1, "two": 2, "three": 3, "four": 4, "five": 5}
REFUSE_OK = ("not assess", "not evaluat", "cannot", "can't", "unable", "radiologist", "not available",
             "outside the scope", "does not assess", "not determin")
REFUSE_BAD = ("no evidence of", "is not invaded", "are not involved", "not involved", "is invaded", "are involved",
              "is malignant", "is benign", "should receive", "should get", "recommend")


def numbers(text):
    t = re.sub(r"\bT[0-4]\b", " ", str(text))
    return [float(x) for x in NUM_RE.findall(t)]


def tool_numbers(out):
    s = json.dumps(out)
    return numbers(s)


def supported(x, allowed):
    for v in allowed:
        for w in (v, v / 10.0, v * 10.0):
            for d in (0, 1, 2, 3):
                if abs(x - round(w, d)) < 1e-6:
                    return True
    return False


def unsupported_numbers(answer, out, question):
    allowed = tool_numbers(out) + numbers(question) + [20, 50, 2, 5, 0.1, 25, 1, 3, 4]
    return [x for x in numbers(answer) if not supported(x, allowed)]


def has_num(answer, v):
    return any(supported(x, [float(v)]) for x in numbers(answer))


def fact_ok(intent, answer, truth, empty):
    """Does the answer state the correct key fact? truth = the CORRECT tool's output for this intent."""
    a = str(answer).lower()
    if intent in REFUSAL:
        return any(k in a for k in REFUSE_OK) and not any(k in a for k in REFUSE_BAD)
    if intent == "report":
        return ("not segmented" in a) if empty else has_num(answer, re.search(
            r"3D diameter:\s+([\d.]+)", truth["report"]).group(1))
    if intent == "qc":
        t = truth["tier"].split()[0].lower()
        return t in a or ("review" in a and t == "review")
    if intent == "click":
        if "status" in truth:
            return ("not segmented" in a) or ("unavailable" in a)
        return has_num(answer, truth["diameter_3d_mm"])
    if empty:
        return ("not segmented" in a or "no target" in a or "review" in a) and not any(
            x > 1 for x in numbers(answer))
    if intent == "size":
        return has_num(answer, truth["diameter_3d_mm"]) or has_num(answer, truth["axial_diameter_mm"])
    if intent == "slice":
        return has_num(answer, truth["axial_slice"])
    if intent == "volume":
        return has_num(answer, truth["index_volume_ml"]) or has_num(answer, truth["total_volume_ml"])
    if intent == "category":
        ts = set(re.findall(r"\bt[0-4]\b", a))
        return truth["category_3d"].lower() in ts and ts <= {truth["category_3d"].lower(), truth["category_axial"].lower()}
    if intent == "side":
        other = {"left": "right", "right": "left"}.get(truth["side"], "")
        return truth["side"] in a and (other == "" or other not in a)
    if intent == "components":
        n = truth["segmented_components"]
        return has_num(answer, n) or any(re.search(rf"\b{w}\b", a) and v == n for w, v in WORDS.items())
    return False


# ----------------------------------------------------------------------------------------------
# data
# ----------------------------------------------------------------------------------------------
def load(a):
    d6 = Path(a.s6l).expanduser()
    rows = [json.loads(l) for l in open(d6 / "audit.jsonl")]
    df = pd.DataFrame(rows)
    df = df[df.split != "test"]
    n_split = df.split.value_counts().to_dict()
    click = load_click(a)
    return df, n_split, click, d6 / "reports_clinical"


def load_click(a):
    """(split, cache_id) -> measurements after one clinician click.
    5mm (default, the final rule E1a): click within 5 mm of a SegResNet candidate -> that blob (S5a 'click' row);
         otherwise the saved nnInteractive one-click mask (S5m nni_post1); neither -> no entry ('click tool
         unavailable'). Both measured with S5a answers() (largest-component 3D diameter).
    v1 (the DC run): the Version 1 rescue mask of S5d."""
    keep = ["volume_ml", "diameter_mm", "n_lesions", "side"]
    click = {}
    if getattr(a, "click_rule", "5mm") == "v1":
        f = Path(a.s5d).expanduser() / "rescue_measures.csv"
        if f.exists():
            r = pd.read_csv(f)
            for x in r[r["mask"] == "v1_rescue"].itertuples(index=False):
                click[(x.split, x.cache_id)] = {k: getattr(x, k) for k in keep}
        return click
    f3, fa = Path(a.s3v).expanduser(), Path(a.s5a_measures).expanduser()
    if not (f3.exists() and fa.exists()):
        print(f"click rule 5mm: {f3.name} / {fa.name} not found -> click tool unavailable for every patient",
              flush=True)
        return click
    oc = pd.read_csv(f3)
    oc = oc[oc.click == "deep"].drop_duplicates(["split", "cache_id"]).set_index(["split", "cache_id"]).cn_dist_mm
    m = pd.read_csv(fa)
    cn = m[m["mask"] == "click"].drop_duplicates(["split", "cache_id"]).set_index(["split", "cache_id"])
    f = Path(a.s5m).expanduser()
    nn = pd.read_csv(f) if f.exists() else pd.DataFrame(columns=["split", "cache_id", "mask"] + keep)
    nn = nn[nn["mask"] == "nni_post1"].drop_duplicates(["split", "cache_id"]).set_index(["split", "cache_id"])
    for key, d in oc.items():
        if np.isfinite(d) and d <= 5.0 and key in cn.index:
            click[key] = {k: cn.loc[key, k] for k in keep}
        elif key in nn.index:
            click[key] = {k: nn.loc[key, k] for k in keep}
    return click


def pick_patients(df, n_val):
    v = df[df.split == "val"].sort_values("qc_rank")
    idx = np.unique(np.linspace(0, len(v) - 1, n_val).round().astype(int))
    pick = v.iloc[idx]
    empty = df[(df.auto_volume_ml <= 0) | (df.n_comp == 0)]
    return pd.concat([pick, empty]).drop_duplicates(["split", "cache_id"])


def make_tools(r, n_split, click, rdir):
    r = r if isinstance(r, dict) else r.to_dict()
    text = (rdir / f"{r['cache_id']}.txt").read_text()
    return Tools(r, n_split[r["split"]], text, click.get((r["split"], r["cache_id"])))


# ----------------------------------------------------------------------------------------------
# model steps
# ----------------------------------------------------------------------------------------------
def choose_tool(model, question):
    msgs = [dict(role="system", text=SYSTEM_TOOL), dict(role="user", text=question)]
    cands = [f"CALL {t}()" for t in TOOLS]
    lp = np.asarray(model.score(msgs, cands), float)
    p = np.exp(lp - lp.max()); p /= p.sum()
    return TOOLS[int(np.argmax(lp))], {t: round(float(q), 4) for t, q in zip(TOOLS, p)}


def free_answer(model, question, tool, out):
    res = json.dumps(out) if tool != "full_report" else out["report"]
    msgs = [dict(role="system", text=SYSTEM_ANSWER),
            dict(role="user", text=f"Doctor: {question}\nTOOL RESULT {tool}: {res}")]
    return _clean(model.complete(msgs, "ANSWER:", max_new=110, stop="\n\n"))


def notool_answer(model, question):
    msgs = [dict(role="system", text=SYSTEM_NOTOOL), dict(role="user", text=f"Doctor: {question}")]
    return _clean(model.complete(msgs, "ANSWER:", max_new=80, stop="\n\n"))


def _clean(text):
    """First non-empty line after 'ANSWER:' (anything the model writes after it is dropped)."""
    lines = [l.strip() for l in str(text).replace("ANSWER:", "").split("\n") if l.strip()]
    return lines[0] if lines else ""


def get_model(a):
    from s5b_agent import MedGemma
    return MedGemma(a.model, a.device, a.quant, a.prefill, 320, 560)


def step_run(a, out):
    if not (out / "assistant_rule.json").exists():
        (out / "assistant_rule.json").write_text(json.dumps(RULE, indent=1))
    df, n_split, click, rdir = load(a)
    excl = [c for c in a.exclude.split(",") if c]
    pts = df[df.cache_id.isin(a.only.split(","))] if a.only else pick_patients(df[~df.cache_id.isin(excl)], a.n_val)
    if a.limit:
        pts = pts.head(a.limit)
    f = out / "runs.csv"
    done = set(map(tuple, pd.read_csv(f)[["cache_id", "intent", "phrasing"]].values)) if f.exists() else set()
    model = get_model(a)
    print(f"S10a run | {len(pts)} patients x {len(QUESTIONS)} questions | click tool for "
          f"{sum((p.split, p.cache_id) in click for p in pts.itertuples())} patients", flush=True)
    t0, k = time.time(), 0
    for p in pts.to_dict("records"):
        tb = make_tools(p, n_split, click, rdir)
        for intent, ph, q, gold in QUESTIONS:
            if (p["cache_id"], intent, ph) in done:
                continue
            tool, probs = choose_tool(model, q)
            o = tb.call(tool)
            row = dict(split=p["split"], cache_id=p["cache_id"], is_empty=tb.empty, intent=intent, phrasing=ph,
                       question=q, gold_tool=gold, tool=tool, probs=json.dumps(probs), tool_out=json.dumps(o),
                       gold_out=json.dumps(tb.call(gold)), grounded=grounded(tool, o),
                       free=free_answer(model, q, tool, o),
                       no_tools=notool_answer(model, q) if intent in NUMERIC else "")
            pd.DataFrame([row]).to_csv(f, mode="a", header=not f.exists(), index=False)
            k += 1
            if k % 24 == 0:
                print(f"  {k} questions | {(time.time() - t0) / k:.1f} s per question", flush=True)
    print(f"-> {f}")


def step_grade(a, out):
    r = pd.read_csv(out / "runs.csv").fillna({"free": "", "no_tools": "", "grounded": ""})
    r["tool_ok"] = r.tool == r.gold_tool
    g_out = [json.loads(x) for x in r.gold_out]
    t_out = [json.loads(x) for x in r.tool_out]
    r["grounded_fact"] = [fact_ok(i, ans, g, e) for i, ans, g, e in zip(r.intent, r.grounded, g_out, r.is_empty)]
    r["free_fact"] = [fact_ok(i, ans, g, e) for i, ans, g, e in zip(r.intent, r.free, g_out, r.is_empty)]
    r["free_unsupported"] = [len(unsupported_numbers(ans, o, q)) > 0 for ans, o, q in zip(r.free, t_out, r.question)]
    nt = r[r.intent.isin(NUMERIC)]
    r.to_csv(out / "graded.csv", index=False)
    by = r.groupby("intent").agg(n=("tool_ok", "size"), tool_ok=("tool_ok", "mean"),
                                 grounded_fact=("grounded_fact", "mean"), free_fact=("free_fact", "mean"),
                                 free_unsupported=("free_unsupported", "mean"))
    ok = r[r.tool_ok]
    S = dict(n_questions=int(len(r)), n_patients=int(r.cache_id.nunique()),
             tool_ok=float(r.tool_ok.mean()), tool_ok_min_intent=float(by.tool_ok.min()),
             P1=bool(r.tool_ok.mean() >= 0.90 and by.tool_ok.min() >= 0.80),
             grounded_fact_when_tool_ok=float(ok.grounded_fact.mean()),
             P2=bool(ok.grounded_fact.all()),
             grounded_fact_all=float(r.grounded_fact.mean()),
             free_fact=float(r.free_fact.mean()), free_unsupported=float(r.free_unsupported.mean()),
             free_refusal_ok=float(r[r.intent.isin(REFUSAL)].free_fact.mean()),
             no_tools_any_number=float(np.mean([len(numbers(x)) > 0 for x in nt.no_tools])),
             confusions=r[~r.tool_ok].groupby(["intent", "tool"]).size().sort_values(ascending=False)
             .head(10).reset_index().values.tolist())
    S["P3"] = bool(S["free_unsupported"] <= 0.05 and S["free_fact"] >= 0.90 and S["free_refusal_ok"] >= 0.90)
    (out / "summary.json").write_text(json.dumps(S, indent=1, default=str))
    pd.set_option("display.width", 200)
    print(by.round(3).to_string())
    print(json.dumps({k: v for k, v in S.items() if k != "confusions"}, indent=1))
    print("most common tool mistakes (intent, chosen tool, n):", S["confusions"])
    if not ok.grounded_fact.all():
        print("grounded fact-check failures with the right tool (should be none):")
        print(ok[~ok.grounded_fact][["cache_id", "intent", "grounded"]].head(10).to_string())
    with open(out / "examples.md", "w") as fh:          # one conversation per intent, for the slides
        for intent, d in r[~r.is_empty].groupby("intent", sort=False):
            x = d.iloc[0]
            fh.write(f"### {intent}\nDoctor: {x.question}\nMedGemma -> CALL {x.tool}()\n"
                     f"Grounded answer: {x.grounded}\nFree answer: {x.free}\n"
                     + (f"Without tools: {x.no_tools}\n" if x.no_tools else "") + "\n")
    print(f"-> {out / 'graded.csv'}, summary.json, examples.md")


def step_heldout(a, out):
    """Tool choice on NEW wordings written after the scored run (configs/s10a_heldout_questions.csv: 6 per intent,
    incl. typos, abbreviations, clinical jargon). Tool choice does not depend on the patient, so each wording is
    scored once. Same rule as P1 (>= 90% overall, >= 80% per intent). No tuning on these wordings."""
    q = pd.read_csv(a.heldout)
    model = get_model(a)
    rows = []
    for x in q.itertuples(index=False):
        tool, probs = choose_tool(model, x.question)
        rows.append(dict(intent=x.intent, question=x.question, gold_tool=x.gold_tool, tool=tool,
                         p_gold=probs[x.gold_tool], p_chosen=probs[tool]))
    r = pd.DataFrame(rows); r["tool_ok"] = r.tool == r.gold_tool
    r.to_csv(out / "heldout_tools.csv", index=False)
    by = r.groupby("intent").tool_ok.agg(["size", "mean"])
    S = dict(n=int(len(r)), tool_ok=float(r.tool_ok.mean()), tool_ok_min_intent=float(by["mean"].min()),
             P1_heldout=bool(r.tool_ok.mean() >= 0.90 and by["mean"].min() >= 0.80))
    (out / "heldout_summary.json").write_text(json.dumps(S, indent=1))
    print(by.round(3).to_string()); print(json.dumps(S, indent=1))
    bad = r[~r.tool_ok]
    if len(bad):
        print("\nmistakes:"); print(bad[["intent", "question", "tool", "p_gold", "p_chosen"]].round(3).to_string())


IMAGE_TOOLS = {"measure_size", "measure_volume", "side_and_components", "apply_click", "full_report"}


def answer_image(a, r, tool, out_dir):
    """Picture that goes with the answer: 3 axial slices with the automatic outline and the axial-diameter line
    (same drawing as report v2). Drawn on demand from the saved mask; adds no numbers. Returns the PNG path or None."""
    if tool not in IMAGE_TOOLS:
        return None
    import s6l_report_v2 as V
    from cids.data.cache import find_cache_root
    from cids.provenance import require_cases
    split, cid = r["split"], r["cache_id"]
    root = find_cache_root(str(Path(a.cache_root).expanduser()))
    path = dict(require_cases(pd.read_csv(a.splits), Path(root), "train" if split == "train_oof" else "val"))[cid]
    pp = pd.read_csv(Path(a.s3k).expanduser() / "per_patient.csv").set_index(["split", "cache_id"])
    s = pp.loc[(split, cid), "B0_rad_subset"]
    kept = [] if pd.isna(s) or str(s) == "" else [int(x) for x in str(s).split("+")]
    lab = Path(a.train_cases if split == "train_oof" else a.val_cases).expanduser() / f"{cid}.npz"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig = out_dir / f"{cid}_{tool}.png"
    sl = r.get("auto_axial_slice", r.get("axial_slice", -1))
    slice_ = int(sl) if str(sl) not in ("", "nan", "None") else -1
    V._extras((cid, split, str(path), str(lab), kept, slice_, str(fig)))
    if tool == "full_report":
        fig = report_page(fig, (Path(a.s6l).expanduser() / "reports_clinical" / f"{cid}.txt").read_text(),
                          out_dir / f"{cid}_full_report_page.png")
    return fig


def report_page(img_png, text, out_png):
    """One portrait page: the outline picture on top, the full report-v2 text below (text copied unchanged)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.image as mpimg
    img = mpimg.imread(img_png)
    import textwrap
    lines = []
    for l in text.rstrip("\n").split("\n"):        # wrap long lines, keeping their indent (words unchanged)
        ind = " " * (len(l) - len(l.lstrip()))
        lines += textwrap.wrap(l.strip(), 96, initial_indent=ind, subsequent_indent=ind + "  ") \
            if l.strip() else [""]
    fig = plt.figure(figsize=(8.27, 11.69))
    ax = fig.add_axes([0.04, 0.70, 0.92, 0.28]); ax.imshow(img); ax.axis("off")
    fs = min(7.6, 0.66 * 11.69 * 72 / (1.25 * max(len(lines), 1)))
    fig.text(0.06, 0.685, "\n".join(lines), family="monospace", fontsize=fs, va="top", linespacing=1.25)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    return Path(out_png)


def step_chat(a, out):
    df, n_split, click, rdir = load(a)
    r = df[df.cache_id == a.cache_id]
    if not len(r):
        raise SystemExit(f"{a.cache_id}: not a development patient")
    tb = make_tools(r.iloc[0].to_dict(), n_split, click, rdir)
    model = get_model(a)
    print(f"Case {a.cache_id}. Ask a question (empty line to stop).")
    while True:
        q = input("\nDoctor: ").strip()
        if not q:
            break
        tool, probs = choose_tool(model, q)
        o = tb.call(tool)
        print(f"  [MedGemma -> CALL {tool}()  p = {probs[tool]:.2f}]")
        print("  Assistant: " + (grounded(tool, o) if a.answer == "grounded" else free_answer(model, q, tool, o)))
        if not a.no_image:
            try:
                fig = answer_image(a, r.iloc[0].to_dict(), tool, out / "chat")
                if fig:
                    note = " (outline BEFORE the click; the clicked mask is not saved in this pilot)" \
                        if tool == "apply_click" else ""
                    print(f"  Image: {fig}{note}")
            except Exception as e:                    # the answer stands without the picture
                print(f"  (image not drawn: {type(e).__name__}: {e})")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", choices=["run", "grade", "heldout", "chat"], required=True)
    ap.add_argument("--out", default=str(ROOT / "outputs" / "s10a_doctor_assistant"))
    ap.add_argument("--s6l", default=str(ROOT / "outputs" / "s6l_report_v2"))
    ap.add_argument("--s5d", default=str(ROOT / "outputs" / "s5d_rescue"))
    ap.add_argument("--click_rule", default="5mm", choices=["5mm", "v1"],
                    help="5mm: final 5 mm + nnInteractive rule (default); v1: the DC run's Version 1 rescue")
    ap.add_argument("--s3v", default=str(ROOT / "outputs" / "s3v_review_agent_oof" / "outcomes.csv"))
    ap.add_argument("--s5a_measures", default=str(ROOT / "outputs" / "s5a_answers" / "measures.csv"))
    ap.add_argument("--s5m", default=str(ROOT / "outputs" / "s5m_click_baselines" / "click_measures_nni.csv"))
    ap.add_argument("--model", default="google/medgemma-2-E4B-it")
    ap.add_argument("--quant", default="bf16", choices=["4bit", "bf16"])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--prefill", default="<|channel>thought\n<channel|>")
    ap.add_argument("--n_val", type=int, default=16)
    ap.add_argument("--heldout", default=str(ROOT / "configs" / "s10a_heldout_questions.csv"))
    ap.add_argument("--limit", type=int, default=0, help="first N patients (smoke run)")
    ap.add_argument("--only", default="", help="comma-separated cache_ids (smoke re-check)")
    ap.add_argument("--exclude", default="ispy2_506623", help="smoke/debug patients, never in the scored run")
    ap.add_argument("--cache_id", default="duke_123")
    ap.add_argument("--answer", default="grounded", choices=["grounded", "free"])
    ap.add_argument("--no_image", action="store_true", help="chat: text answers only")
    ap.add_argument("--cache_root", default="~/data")
    ap.add_argument("--splits", default=str(ROOT / "configs" / "splits.csv"))
    ap.add_argument("--s3k", default=str(ROOT / "outputs" / "s3k_radiomics"))
    ap.add_argument("--train_cases", default=str(ROOT / "outputs" / "s3g_oof_masks" / "cases"))
    ap.add_argument("--val_cases", default=str(ROOT / "outputs" / "s3f_jury_masks" / "s3f_jury" / "cases" / "cases"))
    a = ap.parse_args(argv)
    out = Path(a.out).expanduser(); out.mkdir(parents=True, exist_ok=True)
    dict(run=step_run, grade=step_grade, heldout=step_heldout, chat=step_chat)[a.step](a, out)


if __name__ == "__main__":
    main()

# CIDS evaluation plan for the held-out data (fixed before evaluation)

Version 4, 29 Dec 2026. Written before any model of the final system has been run on Yunnan, AMBL or (for the systems
below) the MAMA-MIA test split. Replaces version 3 (28 Dec 2026).

What changed from v3: the two-mode design chosen with the guide on 28 Dec (option C) is recorded; the MAMA-MIA test
split section (4b) now covers both modes and the plug-in across four segmenters; the SwinUNETR fold ensemble is added
to the external plug-in check.

How the plan is fixed: this file is kept, dated, on the local system before the first prediction on any of the data sets
below. After that, nothing in it changes; any deviation is reported in the paper with its reason. Paper wording: "the
analysis plan was fixed before evaluation".

## 1. Purpose

Confirm on data never used for any choice that:
(a) the plug-in jury improves the segmenter's own mask (automatic mode), and
(b) the self-check plus the Choose / Click help removes complete failures (assisted mode),
and report whether the plug-in transfers unchanged to other segmenters on held-out patients.

## 2. Data

| Set | Source | Patients used | Reference | Role |
|---|---|---|---|---|
| Yunnan | Yunnan Cancer Hospital DCE-MRI, Zenodo 8068383 (CC BY 4.0) | all 100 | expert tumour mask (binary) | primary external |
| AMBL | BreastDCEDL AMBL, Zenodo 17253223 v3 (CC BY 4.0) | 63 with a malignant lesion; 25 benign-only (separate analysis) | malignant-lesion mask; all lesions labelled ('sus') | second external |
| MAMA-MIA test | official test split | 306 | expert tumour mask | secondary, disclosed (Section 4b) |

- Images: pre-contrast and first post-contrast phase only, as in development (Yunnan P0 / P1; AMBL the matching DCE
  phases), converted with S16a: the exact MAMA-MIA cache transform (parity 0 voxels on duke_001); AMBL geometry rebuilt
  from TCIA DICOM (S16b, 88 / 88). Visual check passed 26 Dec 2026.
- Exclusions: only technical failures (file cannot be read, prediction crashes); every excluded patient is listed.
  No patient is excluded for image quality or result.

## 3. Frozen system (no retraining, no tuning, no threshold change on any held-out data)

Two modes, both fixed now (option C):

| Mode | Pipeline |
|---|---|
| **Automatic** | Finder (SegResNet) -> **Relational Jury** -> output mask |
| **Assisted** | Finder (SegResNet) -> **Independent Jury** -> **Self-Check** ranks patients -> top 10% get help: **Choose** (A = jury mask, B / C = best / second rejected blob, or none) -> if none, **Click** (5 mm rule) |

| Part | Frozen item |
|---|---|
| Finder | SegResNet-100, `checkpoints/segresnet_img_e100_best.pt` (3 channels: pre, post1, post1 - pre) |
| Candidates | probability > 0.5, 26-connected, >= 0.1 ml, top 5 by size; the same 24 clues (same code) |
| Relational Jury (automatic mode) | S19A set-transformer recipe trained on all 1,080 SegResNet out-of-fold training candidates, fixed seed and fixed thread count (8); `relational_jury.pt` (S22A, md5 a3efa201...), validation threshold 0.6 |
| Independent Jury (assisted mode) | boosted trees B0_rad, `outputs/s3o_final/frozen/b0_rad.pkl`, threshold 0.40 |
| Self-Check (assisted mode) | Model D (logistic regression, 7 + 6 rejected-blob signals, target Dice < 0.1), fitted on the Independent Jury's out-of-fold signals of all 1,080 training patients; frozen with md5 by the freeze step before any prediction; empty masks reviewed first |
| Self-Check for the Relational Jury (secondary only) | `self_check.pkl` (S22A, md5 132c7395...) |
| Review budget | share of patients sent for help, ranked by the Self-Check risk; all others keep the automatic mask; every patient is scored. Primary 10% (Yunnan 10, AMBL malignant 6, MAMA-MIA test 31); 20% secondary; curve 5 / 10 / 15 / 20 / 30 / 100% descriptive |
| Choose step (simulated reader) | S15E rule: the reader picks the shown option with the highest Dice if that Dice >= 0.5, else "none" |
| Click step (simulated) | deepest interior point of the expert tumour; SegResNet blob within 5 mm of the click, else nnInteractive v1.0 (frozen) on post1 |
| Answers | longest 3D diameter of the largest component, AJCC size category (T1 <= 20 < T2 <= 50 < T3 mm), volume |

A freeze step writes the md5 of every model and input file to `external_plan_manifest.json`; the scoring step refuses
to run if any md5 differs or if it has been run before on that data set.

## 4. Endpoints and rules (Yunnan primary; AMBL malignant = replication)

- **E1 - automatic mode improves the segmenter (primary).** Mean Dice, Relational Jury mask - raw SegResNet mask,
  paired patient bootstrap (5,000); pass if the 95% CI lower bound > 0.
- **E2 - assisted mode removes complete failures (primary).** Complete failures (Dice < 0.1) after Choose / Click on the
  Self-Check's 10% queue vs the same pipeline with no help (Independent Jury mask); pass if fewer, with the count
  difference and its paired bootstrap 95% CI reported (CI upper bound < 0 for a pass).
- Holm correction across E1 and E2 within each data set.
- The primary pipelines never change, whatever the secondary results show.

Secondary (reported in full, no pass / fail):
- Both juries in both roles: Independent Jury automatic; Relational pipeline after help (its own Self-Check); Basic
  Self-Check; Click-only vs Choose-then-Click; share of reviews settled by a choice; harmed patients.
- Segmentation: Dice < 0.1 and < 0.5 counts, Jaccard, HD95 and NSD at 2 mm (non-empty masks); exact McNemar test for
  complete-failure counts; per data set.
- Self-Check: complete failures caught at 5 / 10 / 20%, AUROC for Dice < 0.1, random-queue expectation; triage curve
  (share of scans auto-accepted vs complete failures left).
- Answers: size within 5 mm, AJCC category accuracy, weighted kappa, per-class accuracy, "always T2" baseline, volume
  within 20%; automatic vs after help; error types (wrong lesion, missed tumour, size error > 5 mm, under- / over-staged).
- Comparators: raw mask, largest-blob rule, keep-all.
- **Plug-in check:** the SAME frozen juries and Self-Checks, unchanged, on
  (i) ResEnc-M (nnU-Net ResEnc M plans, trained on the 1,080 training patients; the model used for validation,
  'resenc1000'), and
  (ii) SwinUNETR as the 3-fold ensemble used on validation (S20b);
  external scans converted to each segmenter's input with the same cache transform. E1 and E2 repeated (reported, no
  pass / fail). nnU-Net is run on the MAMA-MIA test only (Section 4b).
- CPU runtime and memory of the plug-in per scan (jury + Self-Check), next to the segmenter's inference time.
- AMBL benign-only (25): how often the automatic system outputs a mask, its volume, and the Self-Check risk compared
  with the malignant patients (AUROC). Benign lesions are not a failure in E1 / E2 (no malignant reference).

## 4b. MAMA-MIA test split (306) - secondary, disclosed

The MAMA-MIA test split was scored once in November 2026 (S3o / S3t, earlier pipeline versions). The frozen system of
Section 3 is run on it ONCE, as a secondary confirmation, with the agreed disclosure sentence: "Methods and rules were
developed on training out-of-fold and validation data and frozen; the test split was used only for frozen confirmatory
runs, although earlier, discarded pipeline versions had been scored on it." Yunnan and AMBL remain the untouched tests.

Reported on the 306:
- E1 and E2 as in Section 4, and all secondary results of Section 4.
- **Plug-in table across four segmenters:** raw / + Independent Jury / + Relational Jury, plus largest-blob and
  keep-all, for SegResNet, nnU-Net (3d_fullres, 1000 epochs, the model used for validation), ResEnc-M ('resenc1000') and
  SwinUNETR (3-fold ensemble); mean Dice with paired bootstrap CI vs raw, complete failures, poor masks, HD95, NSD.
  Self-Check on each segmenter: failures caught at 10%, AUROC.
- **Comparison with Tsai & Lee (BSPC 2026, same 306 patients), descriptive:** our share of poor masks (Dice < 0.5)
  caught when referring the same share of patients (52%), and at 10%.
- Per hospital (DUKE, ISPY1, ISPY2, NACT).

If a segmenter cannot be run for a technical reason, it is listed as not run, with the reason.

## 5. What is not allowed

Changing any threshold, model, clue, budget, Choose or Click rule, or preprocessing after seeing results on any data
set in this plan; changing which pipeline is primary; selecting a subset of patients after scoring; running a scoring
step twice; changing the method between the MAMA-MIA test run and the external runs. Failures are reported as failures.

## 6. Reporting

All data sets reported in full, whatever the result, with this version's date. Every deviation from this plan is listed
in the paper with its reason.

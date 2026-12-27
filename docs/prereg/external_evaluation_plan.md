# CIDS external evaluation plan (pre-registered)

Version 3, 28 Dec 2026, before any model has been run on either external dataset (guide: free hand to proceed).
Committed to the repository and registered on OSF before the first prediction. After registration nothing below changes; any deviation
is reported in the paper with its reason.

## 1. Purpose

Confirm on data from other hospitals, never used for any choice, that (a) the radiomics jury improves the segmenter's
own mask, and (b) the self-check plus one simulated click removes complete failures. MAMA-MIA's test split was already
scored in earlier frozen runs, so these two datasets are the untouched confirmation.

## 2. Data

| Set | Source | Patients used | Reference |
|---|---|---|---|
| Yunnan | Yunnan Cancer Hospital DCE-MRI, Zenodo 8068383 (CC BY 4.0) | all 100 | expert tumour mask (binary) |
| AMBL | BreastDCEDL AMBL, Zenodo 17253223 v3 (CC BY 4.0) | 63 with a malignant lesion (primary); 25 benign-only (separate analysis) | malignant-lesion mask; all lesions labelled ('sus') |

- Images: pre-contrast and first post-contrast phase only, as in development (Yunnan P0 / P1; AMBL the matching DCE
  phases), converted with S16a: the exact MAMA-MIA cache transform (parity 0 voxels on duke_001); AMBL geometry rebuilt
  from TCIA DICOM (S16b, 88/88). Visual check passed 26 Dec 2026.
- Exclusions: only technical failures (file cannot be read, prediction crashes); every excluded patient is listed.
  No patient is excluded for image quality or result.

## 3. Frozen system (no retraining, no tuning, no threshold change on external data)

| Part | Frozen item |
|---|---|
| Segmenter | SegResNet-100, `checkpoints/segresnet_img_e100_best.pt` (3 channels: pre, post1, post1 - pre) |
| Candidates | probability > 0.5, 26-connected, >= 0.1 ml, top 5 by size; same 24 clues (same code) |
| Jury (PRIMARY) | ST: S19A set transformer recipe (24 clues, 2 attention blocks, 3-seed ensemble), trained on all 1,080 SegResNet out-of-fold training candidates with the S19A seed and threshold rule, FIXED thread count (8); frozen with md5 before any external prediction (deterministic: S19C run 0 reproduced S19A exactly) |
| Jury (secondary 1) | B0_rad (boosted trees), `outputs/s3o_final/frozen/b0_rad.pkl`, threshold 0.40 (the November frozen jury) |
| Jury (secondary 2) | J_all: ST recipe trained on the pooled out-of-fold candidates of all four segmenters (SegResNet, nnU-Net, ResEnc-M, SwinUNETR), same seed / threads, frozen |
| Self-check | Model D (logistic regression, 7 + 6 signals, target Dice < 0.1), refitted for EACH jury on that jury's out-of-fold signals of the 1,080 training patients, frozen with md5; empty masks reviewed first |
| Review budget | the share of patients sent to the clinician (ranked by D's risk); all other patients keep the automatic mask, and every patient is scored. Primary 10% (Yunnan 10, AMBL malignant 6), as in development; 20% secondary; full curve 5 / 10 / 15 / 20 / 30 / 100% descriptive |
| Click | simulated deepest interior point of the expert tumour; 5 mm rule: SegResNet blob within 5 mm, else nnInteractive v1.0 (frozen) on post1 |
| Plug-in check (secondary) | ResEnc-M (nnU-Net ResEnc M plans, 1000 epochs, trained on the 1,080 training patients; the model used for validation, 'resenc1000') + the SAME frozen jury and D, unchanged; external scans converted to the nnU-Net 3-channel input with the same cache transform |
| Answers | longest 3D diameter of the largest component, AJCC size category (T1 <= 20 < T2 <= 50 < T3 mm), volume |

A freeze step writes the md5 of every model and input file to `external_plan_manifest.json`; the scoring step refuses
to run if any md5 differs or if it has been run before.

## 4. Endpoints and rules

Primary data set for the rules: Yunnan (100). AMBL malignant (63) is a second replication.

The rules use the PRIMARY jury (ST). The two secondary juries are run and reported in full with the same endpoints,
but never replace the primary, whatever their results.

- **E1 jury improves the segmenter (primary).** Mean Dice, ST jury - raw SegResNet mask, paired patient bootstrap (5,000)
  95% CI lower bound > 0.
- **E2 self-check + one click removes failures (primary).** Complete failures (Dice < 0.1) after one click on D's 10%
  queue are fewer than with no click; reported with the count difference and its bootstrap CI.
- Holm correction across E1 and E2 within each data set.

Secondary (reported, no pass / fail):
- Dice < 0.1 and < 0.5 counts; Jaccard; HD95 (non-empty masks); per dataset.
- Answers: size within 5 mm, AJCC category accuracy, weighted kappa, per-class accuracy, 'always T2' baseline,
  volume within 20%; automatic vs after one click.
- QC: complete failures caught at 5 / 10 / 20%; AUROC for Dice < 0.1; random-queue expectation.
- Blob prompt (S15E rules, simulated reader, Dice >= 0.5): share resolved by a choice, failures vs click.
- Comparators: largest-blob rule, keep-all.
- Plug-in check: E1 and E2 repeated for ResEnc-M + frozen jury + D (reported, no pass / fail); SwinUNETR not run
  (fold models only, no model trained on all 1,080); nnU-Net not run (same family as SegResNet).
- AMBL benign-only (25): how often the automatic system outputs a mask, its volume, and D's risk compared with the
  malignant patients (AUROC). Benign lesions are not a 'failure' in E1 / E2 (no malignant reference).

## 4b. MAMA-MIA test split (306) - secondary, disclosed

The MAMA-MIA test split was scored once in November 2026 (S3o / S3t, B0_rad). The frozen ST jury (and its D) are run
on it ONCE, as a secondary frozen confirmation, reported with the agreed disclosure sentence: methods and rules were
developed on train out-of-fold + validation and frozen; the test split was used only for frozen confirmatory runs,
although earlier, discarded pipeline versions had been scored on it. Yunnan and AMBL remain the untouched tests.

## 5. What is not allowed

Changing any threshold, model, clue, budget, click rule or preprocessing after seeing external data; changing which jury
is primary; selecting a
subset of patients after scoring; running the scoring step twice. Failures are reported as failures.

## 6. Reporting

Both datasets reported in full, whatever the result, with the registration link and this version's date.

# J1 pre-registration: one radiomics jury trained on candidates from several segmenter families

Written 26 Dec 2026, before any SwinUNETR (B3) out-of-fold candidate has been scored by any jury, and
before any pooled jury has been fitted. Committed to the repository so the date is fixed. Nothing below may change
after the first J1 metric is computed; any later change is reported as a deviation with its reason.

## Question

Is the radiomics jury a segmenter-agnostic plug-in? Specifically: if it is trained on candidate blobs from several
segmenter families, does it improve a segmenter family it has never seen?

## Evidence before J1 (already known, not part of the test)

| Segmenter (family) | Raw | SegResNet-trained jury (transfer) | Jury refitted on that segmenter |
|---|---|---|---|
| SegResNet (CNN) | 0.698 | 0.753 (own) | - |
| nnU-Net 3d_fullres (CNN) | 0.688 | 0.758 | - |
| ResEnc-M (residual CNN) | 0.705 | 0.764 | 0.767 (+0.003, n.s.) |

Train out-of-fold, 1,080 patients, mean Dice.

## Data

- Patients: the 1,080 training patients only, out-of-fold for every segmenter. Validation (120) is reported
  descriptively. The 306 test patients are not used. External sets (Yunnan, AMBL) follow the separate external plan.
- Segmenters (family), fixed: SegResNet (CNN), nnU-Net 3d_fullres (CNN), ResEnc-M (residual CNN), SwinUNETR
  (transformer). A state-space model (U-Mamba) was planned and dropped on 26 Dec 2026 02:16, before any J1 result
  (vbk's decision; time). No family is added or removed after this.
- Candidates for every segmenter: the same extraction (probability > 0.5, 26-connected, >= 0.1 ml, top 5 by size)
  and the same 24 clues (7 finder, 15 radiomics, 2 relative), computed by the same code (s6k candidate step).
- Parity checks before any J1 number: SegResNet-only arm reproduces S3k (SegResNet) and B1/E3b transfer Dice;
  refit arm reproduces B1 refit Dice (ResEnc). If parity fails, stop.

## Training rule

- Recipe unchanged: S3k B0_rad (HistGradientBoosting grid, inner-CV threshold, same seeds per outer fold).
- Cross-fitting: S3k outer folds (5). For outer fold f, the jury is trained on candidates of patients outside f and
  scored on patients in f. The same patient appears once per segmenter, so a patient in f is never in training.
- Pool: candidates from every included segmenter stacked, no weighting (each segmenter contributes the same 1,080
  patients and at most 5 candidates per patient).

## Jury recipes (revision 26 Dec 2026 22:55, before any J1 number)

Both recipes are run with the same pools, folds and arms:
- **ST (primary):** the S19A set transformer recipe (fixed hyper-parameters, 3-seed ensemble, inner-CV threshold).
- **HGB (secondary):** the S3k B0_rad boosted-tree recipe (as originally written).
Rule P1 is tested for each recipe separately (Holm across target segmenters within a recipe). The paper's main
claim uses ST; HGB is reported next to it. Reference arms for ST: J_seg = S19B / B3 'ST' (SegResNet-trained ST).

## Arms (for each target segmenter s)

| Arm | Trained on | Role |
|---|---|---|
| raw | - (the segmenter's own mask, probability > 0.5) | reference |
| largest | - (keep the largest blob) | simple baseline |
| J_seg | SegResNet candidates only (= current jury, transfer) | current plug-in |
| **J_loso** | all included segmenters **except s** | **PRIMARY: unseen family** |
| J_all | all included segmenters, including s | descriptive (deployment jury) |
| J_refit | s only | upper reference |
| J_rad_loso | as J_loso but radiomics + relative clues only (no 7 finder clues) | pre-planned fallback |

## Endpoints

- Primary: mean Dice per patient (train out-of-fold), per target segmenter.
- Secondary (reported, no pass rule): Dice < 0.1 and Dice < 0.5 counts, Jaccard, by collection.
- Statistics: paired patient bootstrap (5,000, seed 0), 95% CI; Holm correction across target segmenters within
  each rule.

## Rules

Revised 26 Dec 2026 01:20, still before any J1 number: only the claim the paper makes is a pass / fail rule.

- **P1 (the only pass / fail rule): an unseen family improves.** For every target segmenter s: J_loso - raw mean
  Dice, paired bootstrap 95% CI lower bound > 0, Holm-corrected across target segmenters.
- **P2 (reported, not pass / fail): distance to its own jury.** J_loso - J_refit with CI for every s. Described as
  "close to a jury trained on that segmenter" only if the point estimate is >= -0.020; otherwise the gap is reported
  as it is.
- **P3 (reported, no claim): does pooling help?** J_loso - J_seg with CI for every s other than SegResNet.
- **Fallback F.** If P1 fails for a segmenter s, report J_rad_loso for s (radiomics + relative clues only) and whether
  it passes P1. The claim "image-based clues transfer, segmenter-confidence clues do not" is made only if it does.
- Claims are limited to the families actually tested and to what P1 tests. A failed family is reported as a failure
  with its numbers.

## Not allowed after the first J1 number

Changing the clue set, recipe, thresholds, folds, seeds, segmenter set, pool weighting, margins or the primary arm.
No J1 result is used to tune anything evaluated on Yunnan / AMBL.

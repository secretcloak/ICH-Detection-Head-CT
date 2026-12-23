# Bleed segmentation, DINOv2 failure breakdown and head-crop test: results (runs of 22–23 Dec 2026)

All numbers come from the Kaggle runs of notebook `ich-bleed-segmentation` (Versions 3–5) and `ich-dino-failure-breakdown` (Version 2).
Cut-offs were chosen on BHSD validation only. CQ500 and Seg-CQ500 were never used to choose anything.

## 1. Data

- **BHSD** (5 subtypes, voxel masks, rebuilt from RSNA 2019 scans): 76 train / 20 val / 96 test volumes (official test list); every volume has bleed.
  Leakage check: 13 BHSD test patients are also in our RSNA train (9) or val (4) splits. The "no-overlap" score leaves them out (83 volumes).
- **Seg-CQ500** (Spahr et al. 2023): 51 CQ500 scans with binary bleed masks, used as a subtype-agnostic external test.
  Volume 108 is left out: its reference mask covers nearly a whole hemisphere (about 490 mL), so it was excluded as implausible by a fixed 250 mL limit set before scoring. That leaves 50 volumes.

## 2. Semantic segmentation (U-Net decoder on the classifier's ResNet-18 encoder)

BHSD validation, seed 0: frozen encoder Dice(any) 0.509, fine-tuned 0.511 (subtype mean 0.211 vs 0.226; median volume error 3.0 vs 1.8 mL).
The fine-tuned encoder was chosen and trained with 2 more seeds (val Dice 0.523 and 0.514).
Test mean Dice(any), 3 seeds: **BHSD 0.472 ± 0.015**, **Seg-CQ500 0.581 ± 0.025**.

## 3. Instance segmentation (separate bleeds)

One bleed = one 3D connected region of one subtype, at least 3 mm across (cut-off chosen on validation). Main score: F1 at 3D IoU 0.1.
Route A = U-Net mask split into regions (3 seeds). Route B = Mask R-CNN (seed 0 only, as planned).

| Run | BHSD F1@0.1 [95% CI] | AP | PQ | F1@0.5 | no-overlap F1 | Seg-CQ500 F1@0.1 [95% CI] | AP |
|---|---|---|---|---|---|---|---|
| Mask R-CNN s0 | **0.345** [0.315, 0.375] | 0.248 | 0.084 | 0.128 | 0.342 | 0.397 [0.332, 0.489] | 0.329 |
| U-Net s0 | 0.281 [0.249, 0.313] | 0.156 | 0.053 | 0.083 | 0.278 | 0.393 [0.326, 0.479] | 0.317 |
| U-Net s1 | 0.269 [0.242, 0.296] | 0.150 | 0.050 | 0.079 | 0.271 | 0.396 [0.318, 0.483] | 0.366 |
| U-Net s2 | 0.273 [0.241, 0.306] | 0.162 | 0.061 | 0.095 | 0.265 | 0.368 [0.292, 0.458] | 0.296 |
| U-Net mean ± sd | 0.274 ± 0.006 | | | | | 0.386 ± 0.015 | |

Paired bootstrap over volumes (2,000 resamples), Mask R-CNN minus each U-Net seed:
- BHSD: +0.064 [0.036, 0.091], +0.075 [0.051, 0.103], +0.072 [0.045, 0.099]; no resample crossed zero (p < 0.001, the resampling limit).
- Seg-CQ500 (subtype-agnostic): +0.004, +0.001, +0.029; p = 0.86, 0.96, 0.27. No detectable difference.

So Mask R-CNN separates and labels bleeds better on BHSD, but when only "is this region a bleed" matters (Seg-CQ500), the two routes are level.
The no-overlap scores barely differ from the full scores, so the 13 overlapping patients did not inflate the results.

BHSD F1@0.1 by subtype (Mask R-CNN / U-Net seeds 0–2):
IPH 0.51 / 0.40–0.42, IVH 0.56 / 0.49–0.51, SAH 0.26 / 0.18–0.20, SDH 0.16 / 0.10–0.14, EDH 0.18 / 0.00.

## 4. Segmentation error types (BHSD test, 958 reference bleeds)

| | found | missed | merged | wrong subtype | poor overlap | split | false-alarm predictions |
|---|---|---|---|---|---|---|---|
| Mask R-CNN s0 | 349 | 489 | 49 | 29 | 26 | 16 | 262 |
| U-Net s0 | 267 | 562 | 50 | 25 | 35 | 19 | 251 |

About half of the reference bleeds are missed by both routes. They are tiny: the median missed bleed is 0.12 mL (Mask R-CNN) or 0.14 mL (U-Net),
against 1.2–1.6 mL for bleeds that were found. Most of them are SAH: 552 of the 958 reference bleeds are SAH regions, and 358 (Mask R-CNN) or 407 (U-Net) of those are missed,
which is 73% and 72% of all missed bleeds. Scattered SAH fragments each count as a separate bleed in the reference, which is why the diffuse types pull F1 down.
On Seg-CQ500 the picture is the same (Mask R-CNN: 81 found, 100 missed; U-Net s0: 74 found, 104 missed).

## 5. DINOv2 failure breakdown (CQ500 thick, 443 scans, 3 seeds each, threshold from RSNA val at 90% sensitivity)

| Subgroup | n (pos) | AUROC tuned BiLSTM → DINOv2 | Sensitivity | Specificity |
|---|---|---|---|---|
| All | 443 (187) | 0.907 → **0.938** | 0.850 → 0.868 | 0.793 → 0.872 |
| Calcification | 221 (78) | 0.887 → 0.924 | 0.795 → 0.850 | 0.807 → 0.881 |
| Any artefact | 44 (18) | 0.897 → 0.924 | 0.852 → 0.815 | 0.718 → 0.821 |
| Fair/poor quality | 30 (11) | 0.869 → 0.903 | 0.848 → 0.788 | 0.667 → 0.772 |
| Readers split 2-of-3 | 74 (35) | 0.669 → 0.755 | 0.629 → 0.667 | 0.556 → 0.761 |
| Fracture | 35 (28) | 0.830 → 0.903 | 0.714 → 0.702 | 0.857 → 0.952 |

DINOv2 has higher AUROC in every subgroup and closes most of the calcification gap seen with the ResNet models.
Its sensitivity is slightly lower on artefact, poor-quality and fracture scans, but those groups have 11–28 positives, so no firm claim is made.
Scans the readers disagreed on stay the hardest for both models. Artefact and mimic labels are AI-made (see LABELS_README.md).

## 6. Head-crop test (exploratory)

Each scan was cropped to the head before resizing, and tuned_bilstm_s0 was re-evaluated without retraining.
AUROC no crop → crop: RSNA val 0.9650 → 0.9593, RSNA test 0.9399 → 0.9497, CQ500 thick 0.9068 → 0.9019.
By the rule fixed beforehand (keep only if RSNA val does not drop), the crop is **dropped**. The median crop side was 0.95–0.97 of the image,
so heads already nearly fill the frame and the idea behind the fix does not hold for this data. The DINOv2 crop run was skipped for that reason.

## 7. Limitations

- Mask R-CNN has one seed, so its lead has no seed spread. Its best validation epoch was the last one and its best link IoU was at the grid edge, so it may be under-trained.
- Validation has only 20 volumes; the cut-offs are noisy.
- F1 at IoU 0.5 is low for both routes (≤ 0.13), so boundaries are rough. The app labels volumes as estimates.
- BHSD is drawn from RSNA, the source of our training data; Seg-CQ500 is the only external segmentation test, and it is small (50 scans) and has no subtypes.

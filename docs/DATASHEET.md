# Datasheet: curated ICH evaluation data

Values come from the final run outputs (December 2026).

## 1. Sources and licences
| Dataset | Origin | Size used | Labels | Licence / access |
|---------|--------|-----------|--------|------------------|
| RSNA 2019 Brain CT Haemorrhage (Flanders et al. 2020) | Stanford, Thomas Jefferson (USA), UNIFESP (Brazil) | patient-disjoint subset of ≈3,000 series | slice-level, 5 subtypes + any; mostly single neuroradiologist | Kaggle competition rules (non-commercial research) |
| CQ500 (Chilamkurthy et al. 2018) | centres in India | 443 scans (thick), 444 scans (thin) | scan-level, 3 independent radiologists | Qure.ai CQ500 research licence (non-commercial research use) |
| BHX v1.1 (Reis et al. 2020) | boxes on CQ500 | 1,790 boxed slices on 163 thick scans | bounding boxes per subtype | CC BY-SA 4.0 |
| **Ours**: artefact / mimic / quality labels | CQ500 thick series | 443 scans | **AI-made** (visual review of contact sheets; see report Section 9), compared with an automatic heuristic | released with project, marked AI-made |

## 2. Curation pipeline
1. DICOM → HU with RescaleSlope/Intercept (and the RSNA 12-bit intercept fix).
2. Slices sorted by z-position; spacing measured from z, falling back to SliceThickness.
3. Resized to 224×224 (area interpolation), clipped to [−1024, 3071] HU, stored as int16 per scan.
4. RSNA: scans with fewer than 10 slices are dropped; subset sampled to 40% positive.
   Split 70/15/15 **by patient**, stratified on "any".
5. CQ500: bone-kernel series dropped; "thick" = series closest to 5 mm; "thin" = thinnest soft-tissue series;
   labels = majority (≥2/3) per finding; vote count kept.
6. Scanner manufacturer/model and spacing recorded per scan.

## 3. Final splits
Counts from the saved prediction files of the final runs (one row per scan). The RSNA train split is the rest of the
≈3,000-series subset; its exact size, the patient counts and the split hash are not stored in the run outputs
(`scripts/freeze_splits.py` writes them next to the cached data).

| Split | Scans | Positive (any) | Prevalence | Notes |
|-------|-------|----------------|------------|-------|
| RSNA train | ≈2,100 | ≈40 % by design | ≈40 % | training only |
| RSNA val | 451 | 181 | 40.1 % | early stopping, tuning, threshold, temperature |
| RSNA test | 444 | 171 | 38.5 % | internal test |
| CQ500 thick | 443 | 187 | 42.2 % | spacing: 371 at 3.5–6 mm, 49 at 1.5–3.5 mm, 23 at ≤1.5 mm |
| CQ500 thin | 444 | 188 | 42.3 % | thickness-shift test |

Scanner manufacturer/model came out empty for the CQ500 series, so no per-scanner breakdown is possible.
BHX localisation covers 163 CQ500 thick scans (1,790 boxed slices).

Leakage check: `freeze_splits.py` asserts no PatientID occurs in two RSNA splits. Threshold and temperature
use RSNA-val only. CQ500 is never used for training or model selection.

## 4. Our annotation protocol
- Unit: one CQ500 scan (thick series), viewed as a contact sheet (brain window + bone window).
- Fields: `artefact` (none / streak_beam_hardening / motion / metal / noise / other), `mimic`
  (none / calcification / postop_change / tumour_or_mass / dense_vessel_or_dural / other), `image_quality`
  (good / fair / poor), `notes`.
- Blinding: the labeller did not see bleed labels, model outputs or the heuristic labels.
- **Who labelled:** the labels were made by an AI model from the contact sheets (see report Section 9) on 2026-12-11,
  not by radiologists or by the students.
  File: `labelling/labels.csv`; see `labelling/LABELS_README.md`.
- **Second opinion:** an automatic heuristic (`scripts/auto_label.py`: metal fraction, residual noise, streaks near bone,
  z-jumps) labelled the same scans independently. The AI labeller did not see it until all labels were written.
- Limitations: the sheets are downsampled, so subtle motion and noise can be missed. These labels describe image
  appearance, not diagnosis, and are not clinical ground truth.

| Comparison | Result |
|-------|---------------|
| AI vs heuristic, artefact class (443 scans) | 86.7 % exact agreement, Cohen's κ 0.37 |
| AI vs heuristic, artefact present yes/no | 89.8 % agreement (AI flagged 44, heuristic 57, both 28) |
| Main disagreements | 14 heuristic "motion" flags not visible on sheets; 11 dental-metal flags with no streak reaching the brain |

| Class counts (AI labels) | |
|---|---|
| artefact | none 399, metal 17, noise 12, other 11, streak 4, motion 0 |
| mimic | calcification 221, none 217, tumour/mass 2, dense vessel/dural 2, other 1 |
| image_quality | good 413, fair 25, poor 5 (scans 43, 125, 136, 173 and 345 are mostly non-head series) |

## 5. Known biases and gaps
- RSNA single-reader labels with documented under-labelling (Flanders et al. 2020). Site-specific
  anonymisation signatures are a possible shortcut.
- CQ500 excludes post-operative scans and children under 7, is Indian not Pakistani, and has 2-of-3 reader cases
  where the reference is uncertain.
- No age or sex used. No local Pakistani data, so no claim of local validity.

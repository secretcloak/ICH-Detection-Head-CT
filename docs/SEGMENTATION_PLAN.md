# Bleed segmentation extension: plan

## Why
The classifier says *whether* a scan bleeds and which subtype, and Grad-CAM gives only a coarse hint of *where*
(Grad-CAM peak inside a BHX box in about a quarter of bleeding CQ500 scans). An emergency doctor needs to see the bleed and,
ideally, its volume. We therefore add a pixel-level segmentation head to the slice encoder and train it on
open voxel-level labels, then check on CQ500 (unseen country and scanners) whether the predicted masks fall
inside the radiologist-drawn BHX boxes.

## Data
* **BHSD** (Wu et al., 2023, "BHSD: A 3D Multi-class Brain Hemorrhage Segmentation Dataset", MLMI/MICCAI workshop,
  arXiv:2308.11298; Hugging Face `WuBiao/BHSD`). 192 head CT volumes with voxel masks for the five subtypes
  (EDH, IPH, IVH, SAH, SDH), the same five subtypes as RSNA. The volumes are rebuilt from RSNA 2019 scans.
  File names hold the RSNA PatientID and StudyInstanceUID (`ID_<patient>_ID_<study>.nii.gz`).
* **Leakage control.** Because BHSD comes from RSNA, any BHSD patient that is also in our RSNA validation or test
  split is reported, and the RSNA-test AUROC of the segmentation models is recomputed without them. CQ500, the
  external test set, is untouched by BHSD.
* **Split.** BHSD's own 96 / 96 train/test split is kept. 20 training volumes (patient-grouped, fixed seed) are
  held out as validation for tuning. The BHSD test volumes are scored once, at the end.
* **External localisation check.** BHX boxes on CQ500 (already used for the Grad-CAM pointing game).

## Model
The tuned CNN-BiLSTM keeps its classification path unchanged. A light U-Net decoder (Ronneberger et al., 2015)
reads the ResNet-18 feature maps at strides 4, 8, 16 and 32 through skip connections and predicts, for every
slice, 6 channels at 224 x 224: background + the five subtypes (softmax). Classification and segmentation share
the encoder, so the segmentation labels can also act as extra supervision for the classifier (multi-task learning).

## Loss
Segmentation: cross-entropy + soft Dice over the five bleed channels (the usual nnU-Net combination, Isensee et
al., 2021), computed only on BHSD slices. Classification: the existing scan + slice BCE on RSNA.
Multi-task total = L_cls + lambda * L_seg.

## Fine-tuning plan (tuned on BHSD validation + RSNA validation only; CQ500 never used for choices)
1. `seg_frozen`: encoder frozen (tuned_bilstm weights), train only the decoder. Shows what the classifier's
   features already know about where the bleed is.
2. `seg_ft`: then unfreeze the encoder with a 10x smaller learning rate than the decoder.
3. `seg_mtl`: multi-task, alternating RSNA classification batches and BHSD segmentation batches, lambda in {0.5, 1}.
Selection rule: highest mean validation Dice, provided RSNA validation AUROC(any) drops by no more than 0.005
from tuned_bilstm. The winner is trained with 3 seeds.

## Metrics
* BHSD test: Dice and IoU per subtype and overall (any-bleed), bleed-volume error in mL, scan-level detection
  from the mask (bleed volume > threshold).
* CQ500 (external): mask pointing game (peak bleed-probability pixel inside a BHX box), share of predicted bleed
  pixels inside boxes, compared with the Grad-CAM pointing game; scan-level AUROC kept from the classifier
  (checked that it does not drop).
* Latency of the decoder per scan.

## Schedule (one milestone per day, 19-28 Dec)
| Day | Date | Milestone |
|---|---|---|
| 1 | 19 Dec | Plan; BHSD preprocessing into the cache (NIfTI to windowed slices + masks), split, RSNA overlap check |
| 2 | 20 Dec | Slice dataset with paired image/mask augmentation; U-Net decoder on the ResNet-18 encoder |
| 3 | 21 Dec | Dice + CE loss, segmentation metrics, segmentation training script; CPU smoke test |
| 4 | 22 Dec | Kaggle: BHSD into the cache, first run (`seg_frozen`, seed 0) |
| 5 | 23 Dec | Fine-tuning runs (`seg_ft`, `seg_mtl`), selection on validation |
| 6 | 24 Dec | Winner with 3 seeds; BHSD test Dice; check classification AUROC |
| 7 | 25 Dec | CQ500 localisation against BHX boxes: masks vs Grad-CAM; figures |
| 8 | 26 Dec | Prototype app shows the bleed mask overlay and volume; segmentation failure cases |
| 9 | 27 Dec | Results notebook section and docs |
| 10 | 28 Dec | README and final results |

## Limitations (known in advance)
* BHSD is small (192 volumes) and comes from the same source as RSNA, so the Dice score is in-distribution; the
  CQ500 check is boxes, not masks, so it measures localisation, not boundary accuracy.
* 2D slice decoder (with the 3 CT windows as channels); no 3D context in the masks themselves.
* Research use only.

## References
* Wu B, et al. BHSD: A 3D multi-class brain hemorrhage segmentation dataset. MLMI 2023 (MICCAI workshop), LNCS 14348. arXiv:2308.11298.
* Ronneberger O, Fischer P, Brox T. U-Net: convolutional networks for biomedical image segmentation. MICCAI 2015.
* Isensee F, et al. nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation. Nat Methods 2021;18:203-211.
* Reis EP, et al. Brain Hemorrhage Extended (BHX), PhysioNet 2020. doi:10.13026/9cft-hg92

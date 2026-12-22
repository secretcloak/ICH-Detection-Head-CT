# Bleed segmentation extension: plan

## Why
The classifier says *whether* a scan bleeds and which subtype, and Grad-CAM gives only a coarse hint of *where*
(Grad-CAM peak inside a BHX box in about a quarter of bleeding CQ500 scans). An emergency doctor needs to see the bleed and,
ideally, its volume. We therefore add a pixel-level segmentation head to the slice encoder and train it on
open voxel-level labels, then test on CQ500 (unseen country and scanners) against Seg-CQ500 masks and the
radiologist-drawn BHX boxes.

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
* **External tests.** Seg-CQ500 masks (51 CQ500 scans) and BHX boxes on CQ500 (already used for the Grad-CAM
  pointing game).

## Model
The tuned CNN-BiLSTM keeps its classification path unchanged. A light U-Net decoder (Ronneberger et al., 2015)
reads the ResNet-18 feature maps at strides 4, 8, 16 and 32 through skip connections and predicts, for every
slice, 6 channels at 224 x 224: background + the five subtypes (softmax). Classification and segmentation share
the encoder, so the segmentation labels can also act as extra supervision for the classifier (multi-task learning).

## Loss
Segmentation: cross-entropy + soft Dice over the five bleed channels (the usual nnU-Net combination, Isensee et
al., 2021), computed only on BHSD slices. Classification: the existing scan + slice BCE on RSNA.
Multi-task total = L_cls + lambda * L_seg.

## Instance segmentation (added 22 Dec)
Semantic masks say which pixels are blood; instance segmentation also says how many separate bleeds there are,
with the type and volume of each. One bleed = a connected 3D region of one subtype, ignoring regions under 3 mm
across (BHSD has no bleed-by-bleed labels, so the reference is built with this rule). Two routes are compared:
* **A: U-Net + splitting.** The U-Net mask (above) is split into connected regions (`ich/instances.py`).
* **B: Mask R-CNN** (He et al., 2017; torchvision ResNet-50 FPN v2, COCO weights, smaller anchors, slices at
  512 px; `ich/maskrcnn.py`). Its 2D detections are linked across neighbouring slices into 3D bleeds.

Research question: with under 100 labelled training scans, does Mask R-CNN find and separate bleeds better than a
split U-Net, and does the answer hold on Indian scans? The two routes differ in backbone and starting weights as
well as method, so the conclusion is about two complete systems.

Known limits of the bleed rule: two touching bleeds of one type count as one; the rule matches how route A works,
so it may favour route A; subarachnoid and intraventricular blood spreads and is hard to count, so those two are
reported separately from the three countable types.

## Training plan (choices on BHSD validation + RSNA validation only; CQ500 is never used for choices)
1. U-Net `seg_frozen` (decoder only) and `seg_ft` (encoder unfrozen after 4 epochs at a 10x lower learning rate),
   seed 0. The better one on validation Dice is trained with seeds 1 and 2. The multi-task variants are dropped
   for time.
2. Mask R-CNN, seed 0 (reported as preliminary).
3. Cut-offs (U-Net: probability and minimum size; Mask R-CNN: score and slice-linking overlap) set on validation.

## Metrics
* Instances (main): detection F1 at 3D IoU >= 0.1 on BHSD test (nnDetection, Baumgartner et al., 2021, uses
  0.1); also F1 at IoU 0.5, average precision, panoptic quality, count error and volume error, per subtype and
  for the countable (EDH, IPH, SDH) vs diffuse (SAH, IVH) types.
* Semantic: Dice / IoU per subtype and for any bleed, bleed-volume error in mL.
* Leakage: BHSD comes from RSNA. BHSD validation/test patients that are also in our RSNA training split are
  counted (`rsna_split` in `manifest_seg.csv`); if there are many, the scans without overlap give the main score.
* External (CQ500): Dice and F1 on Seg-CQ500 (51 CQ500 scans with radiologist masks, Zenodo 8063221, CC BY 4.0),
  if its scans match ours; BHX boxes: mask pointing game against Grad-CAM, false alarms per normal scan.
* Statistics: paired bootstrap over scans, as in the rest of the project. Test sets are scored once.

## Schedule
| Day | Date | Milestone |
|---|---|---|
| - | 19-21 Dec | Plan, BHSD preprocessing, U-Net decoder, loss/metrics, training and Kaggle scripts |
| - | 22 Dec | Instance splitting, linking and scores; Mask R-CNN code; Kaggle driver update |
| 1 | 23 Dec | BHSD on Kaggle + overlap count; U-Net frozen and fine-tuned (seed 0); Seg-CQ500 check |
| 2 | 24 Dec | Mask R-CNN (seed 0); U-Net winner seeds 1-2; cut-offs on validation |
| 3 | 25 Dec | Score the test sets once; results frozen 18:00 PKT; bleed outlines in the app |
| 4 | 26 Dec | Report section, final package |

## Limitations (known in advance)
* BHSD is small (192 volumes) and comes from the same source as RSNA, so the Dice score is in-distribution; the
  CQ500 check is boxes, not masks, so it measures localisation, not boundary accuracy.
* 2D slice decoder (with the 3 CT windows as channels); no 3D context in the masks themselves.
* Research use only.

## References
* Wu B, et al. BHSD: A 3D multi-class brain hemorrhage segmentation dataset. MLMI 2023 (MICCAI workshop), LNCS 14348. arXiv:2308.11298.
* Ronneberger O, Fischer P, Brox T. U-Net: convolutional networks for biomedical image segmentation. MICCAI 2015.
* He K, Gkioxari G, Dollar P, Girshick R. Mask R-CNN. ICCV 2017.
* Baumgartner M, et al. nnDetection: a self-configuring method for medical object detection. MICCAI 2021.
* Isensee F, et al. nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation. Nat Methods 2021;18:203-211.
* Reis EP, et al. Brain Hemorrhage Extended (BHX), PhysioNet 2020. doi:10.13026/9cft-hg92

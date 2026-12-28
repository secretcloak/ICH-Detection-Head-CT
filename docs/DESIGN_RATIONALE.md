# Design rationale: robust intracranial haemorrhage detection across countries and scanners

This document explains **why** each part of the system exists, what the literature says about it, and which
experiment tests it. Every numbered reference at the end has been checked against PubMed, the publisher, or the
dataset page. Fill in the `[result]` placeholders only with numbers from your own runs.

---

## 1. Problem and research question

Non-contrast head CT is the first-line emergency scan for head injury and stroke, and a missed intracranial
haemorrhage (ICH) is life-threatening. Deep-learning ICH detectors reach expert-level AUROC on data from the
institutions they were trained on [4, 5, 8]. Two things are less clear. First, does that performance transfer to
a different country, population and scanner fleet? Second, does it survive a change in how the CT was
reconstructed, especially slice thickness? In Pakistan, as in much of South Asia, night-time radiology cover is
thin, so a triage aid would have the most value exactly where it has never been validated. Medical imaging models
are known to lose performance across hospitals and to exploit site-specific shortcuts [10, 23]. The RSNA dataset
itself carries site-specific anonymisation signatures, which its authors flag as an intrinsic bias [2].

**Research question.** When a 2D-CNN ICH detector is trained only on RSNA (USA and Brazil) and tested on an unseen
South Asian dataset (CQ500, India), do three design choices each improve (a) discrimination, (b) calibration, and
(c) robustness to scanner and slice-thickness shift? The three choices are: multi-window CT input, explicit
across-slice sequence modelling, and physically motivated slice-thickness augmentation.

This question cannot be answered by writing code. It needs controlled experiments on external data (handout §3).

**Hypotheses** (each maps to one controlled ablation):

| ID | Hypothesis | Ablation that tests it | Primary metric |
|----|------------|------------------------|----------------|
| H1 | Multi-window input improves detection, most of all for bleeds next to bone (subdural, epidural), and transfers better to CQ500 | `abl_no_multiwindow` vs `proposed_bilstm` | CQ500 AUROC (any + subtypes) |
| H2 | Reading across slices (BiLSTM) improves scan-level AUROC and cuts single-slice false positives from artefacts | `abl_no_sequence` vs `proposed_bilstm` | CQ500 AUROC, FP rate, ECE |
| H3 | Thickness augmentation reduces the performance drop from thick (≈5 mm) to thin (≤1.25 mm) reconstructions | `abl_no_thick_aug` vs `proposed_bilstm` | AUROC drop thick→thin, ECE on thin |
| H4 (secondary) | Calibration degrades under dataset shift, and temperature scaling fitted on source data only partly fixes it [12, 13] | all models, before/after temperature scaling | ECE, Brier on CQ500 |

---

## 2. Data and curation (rubric: 20 marks)

**Training source: RSNA 2019 Brain CT Haemorrhage Challenge** [2]. 25,312 exams from Stanford, Thomas Jefferson
(USA) and UNIFESP (Brazil). Labels are slice-level, for five subtypes plus "any". Series have 20–60 axial images
3–5 mm thick. Most training exams were labelled by **one** neuroradiologist, and the authors report
under-labelling, over-labelling and subtype confusion as known label noise [2]. Because of the compute budget we
use a patient-disjoint subset of about 3,000 series, enriched to 40% positive (§2.3).

**External test: CQ500** [1]. 491 scans from Indian centres that did not contribute training data to the original
Qure.ai work. Each scan was read independently by three radiologists. The original study excluded post-operative
scans and children under 7 [1], so our mimic analysis cannot cover post-surgical change. Each patient has several
reconstructions (thin and thick, soft-tissue and bone kernel). This lets us test thickness shift *within the same
patients*, which is a controlled experiment that a single-reconstruction dataset cannot offer.

**Localisation labels: BHX** [3]. Bounding boxes for CQ500 bleeds (6,283 manually drawn boxes on 3,558 images,
plus extrapolated boxes on other series), linked by SOPInstanceUID. CC BY-SA 4.0.

### 2.1 Curation steps and why

1. **Rebuild whole scans from DICOM** and sort by `ImagePositionPatient[z]`, not by file name or InstanceNumber,
   which are unreliable across vendors. Slice spacing is measured from z-positions.
2. **Hounsfield-unit conversion** with RescaleSlope and RescaleIntercept, including the known fix for RSNA files
   that store 12-bit data with a wrong intercept.
3. **Patient-level split** (`StratifiedGroupKFold`, grouped by PatientID, stratified on "any"). Slice-level or
   series-level random splits leak the same patient into train and test and inflate results [11].
   `scripts/freeze_splits.py` asserts there is no overlap and writes a SHA-256 of the frozen split file.
4. **Majority vote over the three CQ500 readers** (≥2 of 3) for each finding. We keep the vote count, so we can
   analyse the "2-of-3" scans, where the reference itself is uncertain.
5. **Series selection in CQ500**: drop bone-kernel series. The "thick" test set takes the series closest to 5 mm,
   and the "thin" test set takes the thinnest soft-tissue series.
6. **Metadata recorded** per scan: slice spacing, manufacturer and model, and number of slices. These are used
   for subgroup analysis.
7. **Our own annotation: artefacts and mimics** (`scripts/labelling.py`). Both students independently label every
   CQ500 scan for artefact type, haemorrhage mimics (calcification, dense vessels, tumour) and image quality,
   *blinded to the bleed label*. We report Cohen's κ and adjudicate disagreements together. This is the original
   data contribution. It turns "the model failed" into "the model fails on streak artefacts", which is what the
   error-analysis marks reward.

### 2.2 Leakage controls
- No patient appears in more than one RSNA split (checked automatically).
- RSNA and CQ500 come from different countries and institutions, so there is no cross-dataset patient overlap.
- Thresholds and temperature are fitted on **RSNA validation only**. CQ500 is never used for model selection,
  threshold choice or calibration. Otherwise "external" performance would be optimistic.
- Hyper-parameters are fixed before looking at CQ500 results.

---

## 3. Architecture (rubric: "mathematically justified adaptation")

```
DICOM series → HU volume (S×H×W) → 3 windows per slice (S×3×224×224)
   → shared 2D CNN encoder (ResNet-18, ImageNet init) → slice features h_1..h_S
   → [sequence model: BiLSTM | transformer | none] → per-slice logits (6)
   → scan logits = ½·(attention-pooled head + max over slice logits)
```

### 3.1 Multi-window input (H1)
A window with centre *c* and width *w* maps HU to [0,1]:
`W(x) = clip((x − (c − w/2)) / w, 0, 1)`.
Fresh blood is about 50–90 HU and brain is about 25–40 HU. Across the full CT range (about 4,000 HU) that
contrast is roughly 1% of the input dynamic range. In the brain window (c=40, w=80) it is about 50%, so the
features that separate blood from brain get about 50× more input range. One window, however, clips everything
above 80 HU to white, which hides blood next to the skull (subdural, epidural). So we stack three physically
meaningful windows (brain 40/80, subdural 80/200, bone 600/2800) as the three input channels. This reuses the
3-channel ImageNet stem with no architecture change. Multi-window input was used by explainable ICH detectors
trained on small datasets [5] and by the RSNA challenge winners [8].
*Control:* the single-window ablation repeats the brain window in all three channels, so parameter count and
pre-training are identical, and only the information content changes.

### 3.2 Across-slice sequence model (H2)
Radiologists scroll through slices. A bleed is a 3D object that usually spans several adjacent slices, while many
false positives (beam-hardening streaks near the skull base, partial-volume of bone) appear on single slices.
A 2D CNN sees each slice alone. A bidirectional LSTM [17, 18] over the slice features gives each slice context
from both directions:

`→h_t = LSTM(f_t, →h_{t−1})`, `←h_t = LSTM(f_t, ←h_{t+1})`, `g_t = f_t + [→h_t ; ←h_t]`

The residual `f_t + …` means the sequence model can only *add* context to the per-slice evidence, which keeps
training stable. Joint CNN–RNN designs are established for ICH [6, 7, 8]. The RSNA winner combined a 2D CNN with
sequence models and kept an AUROC of 0.949 on CQ500 [8], which gives a strong external reference point for us.

**Why a BiLSTM rather than a transformer as the main model.** A scan has only about 30–40 slices. Over such
short sequences, a recurrent model's built-in ordering and locality bias is an advantage, and it has fewer
parameters to fit from about 2,000 training scans. Self-attention [19] has no locality prior and needs
positional encodings, and transformers are known to need more data to beat models with stronger inductive
biases [21]. We do not just assume this: `alt_transformer` swaps the BiLSTM for a 2-layer transformer encoder at
the same width, so the choice is tested empirically.

### 3.3 Scan-level pooling
Scan-level ICH is a multiple-instance problem: a scan is positive if **any** slice is positive. Max-pooling over
slice logits encodes exactly this assumption but is noisy, because one bad slice decides. Attention pooling [16]
learns a soft weighting `a_t = softmax(wᵀg_t)`, `z = Σ a_t g_t`. We average the two, which keeps the MIL logic
and smooths it.

### 3.4 Loss
Multi-label weighted binary cross-entropy at **both** slice and scan level:
`L = Σ_k w_k BCE(ŷ_scan,k, y_scan,k) + λ · mean_{valid slices} Σ_k w_k BCE(ŷ_t,k, y_t,k)`, with w_any = 2
(the triage decision) and λ = 1. Slice labels exist for RSNA only. The slice loss is masked for padding, and for
CQ500 it is absent, so the same model trains on slice labels and predicts at scan level, as in [6].

### 3.5 Slice-thickness augmentation (H3)
A CT voxel value is the average attenuation over the slice thickness *t* (the partial-volume effect):
`I_t(z) = (1/t) ∫_{z−t/2}^{z+t/2} μ(z′) dz′`.
A bleed of extent *d < t* along z has its contrast reduced by about *d/t*. So thick slices dilute small bleeds,
while thin slices keep contrast but are noisier: image noise scales as σ ∝ 1/√t because fewer photons
contribute. A model trained only on 3–5 mm RSNA slices [2] has never seen either regime outside that range, and
CQ500 includes sub-millimetre reconstructions. Our augmentation simulates both regimes *from the physics*:
- **Thicker** (factor f > 1): average f adjacent slices, which is exactly the integral above. The slab label is
  the max of its source labels.
- **Thinner** (f < 1): interpolate along z and add Gaussian noise with σ_add = σ₀·√(1/f − 1), so the total noise
  σ₀/√f matches the 1/√t law. (Interpolation alone would wrongly give thin slices *less* noise.)

The target thickness is drawn uniformly from 2.5–10 mm with probability 0.6 per scan.

### 3.6 Encoders compared
- **ResNet-18** [20]: small, fast, and well-understood. It is the default for all controlled comparisons.
- **DeiT-tiny ViT** [21] (`mw_vit`): answers "do vision transformers transfer better under shift?" at a
  similar compute budget.
- **DINOv2 ViT-S/14** [25] (`dino_slice`, `dino_bilstm`, added after the main experiments): a 22M-parameter ViT
  pretrained by self-supervision on 142M curated natural images. Self-supervised features transfer to radiology tasks,
  CT included, better than supervised ImageNet features in a published benchmark [26]. That makes it a strong
  candidate for our main question, which is robustness under scanner and site shift. The slice feature is [CLS, mean
  patch token]. Fine-tuning uses layer-wise learning-rate decay [27, 28], so the early, general layers move less than
  the late ones. The aim is to keep the pretrained features (the same idea as warm start and freezing, see
  TUNING_AND_ABLATIONS). Grad-CAM uses the 16×16 patch-token map. Two recipes were tuned on RSNA validation only,
  with the selection rule fixed in advance.

---

## 4. Evaluation design (rubric: 25 + 25 marks)

| Metric | Why |
|--------|-----|
| AUROC (any + 5 subtypes), 95% bootstrap CI | Threshold-free discrimination. CI because CQ500 has only 491 scans. |
| Sensitivity and specificity at a threshold fixed on RSNA-val for ≥90% sensitivity | A triage aid must not miss bleeds, and the threshold must be chosen without seeing the test set. |
| ECE (15 bins) and Brier, before and after temperature scaling [12] | Clinicians act on the probability. Calibration often breaks under shift [13]. |
| AUROC drop RSNA-test → CQ500-thick, and CQ500-thick → CQ500-thin | Direct measures of country/scanner shift and thickness shift. |
| Grad-CAM pointing game on BHX boxes [14] | Is the model looking at the bleed? Saliency maps are imperfect localisers [15], so we report this as supporting evidence only. |
| Top-slice hit rate | Does the most suspicious slice actually contain a box? |
| Latency per scan | Deployability on modest hardware. |
| MC-dropout std [22] | Per-scan uncertainty for the prototype. We test whether errors have higher uncertainty. |

**Statistics.** Every configuration runs with **3 seeds**, and we report mean ± sd. Differences between two
configurations are tested with a **paired bootstrap on the same CQ500 scans** (`ich/compare.py`). This is more
powerful than comparing separate CIs, and it avoids over-claiming from a single run [11].

**Fair comparison controls.** Same subset, splits, encoder, optimiser, schedule, epochs, image size and seeds.
Exactly one factor changes per ablation.

### 4.1 Experiment grid

| Name | Windows | Sequence | Thickness aug | Role |
|------|---------|----------|---------------|------|
| `cnn_baseline` | brain only | none (max) | no | simple baseline |
| `mw_cnn` | 3 | none | no | configuration 2 |
| `mw_vit` | 3 | none, DeiT-tiny encoder | no | configuration 3 (CNN vs ViT) |
| `proposed_bilstm` | 3 | BiLSTM | yes | proposed |
| `abl_no_multiwindow` | brain only | BiLSTM | yes | ablation for H1 |
| `abl_no_sequence` | 3 | none | yes | ablation for H2 |
| `abl_no_thick_aug` | 3 | BiLSTM | no | ablation for H3 |
| `alt_transformer` | 3 | transformer | yes | sequence-model choice |

That is 4 configurations (handout minimum 3) and 3 controlled ablations (handout minimum 3), plus one design
check.

---

## 5. Failure and robustness analysis plan
1. Error rates by scanner, slice-spacing bin, reader agreement (2-of-3 vs unanimous), fracture, and **our**
   artefact and mimic labels (`ich/failure_analysis.py` → `error_rates.csv`).
2. Visual review of the 20 most confident false negatives and false positives (brain window, subdural window,
   Grad-CAM). Assign a root cause to each in `errors.csv`.
3. Test the root causes, don't just list them. For example: if false negatives cluster in small bleeds (others
   report false negatives concentrated in bleeds under 1 mL [24]) or in thin slices, check whether thickness
   augmentation reduces exactly that group. If false positives cluster on streak artefacts, check whether the
   sequence model reduces them.
4. Calibration under shift: reliability diagrams on RSNA-test vs CQ500.

## 6. Threats to validity (say these before the examiner does)
- CQ500 is Indian, not Pakistani. It is a *proxy* for South Asian practice, not local validation.
- The reference standard is radiologist consensus, not clinical follow-up. RSNA training labels mostly come from
  a single reader [2].
- We train on a subset of RSNA because of compute. Absolute AUROCs will sit below the full-data literature [8].
  The research question is about *relative* effects, which a subset can still answer.
- Grad-CAM localisation is coarse (7×7 feature map upsampled) and is not a segmentation [15].
- Research-only triage aid. No clinical claims (handout DL-08 sets the same standard).

---

## References (verified)
1. Chilamkurthy S, et al. Deep learning algorithms for detection of critical findings in head CT scans: a retrospective study. *Lancet* 2018;392:2388–96. doi:10.1016/S0140-6736(18)31645-3
2. Flanders AE, Prevedello LM, Shih G, et al. Construction of a machine learning dataset through collaboration: the RSNA 2019 Brain CT Hemorrhage Challenge. *Radiol Artif Intell* 2020;2(3):e190211. doi:10.1148/ryai.2020190211
3. Reis EP, et al. Brain Hemorrhage Extended (BHX): bounding box extrapolation from thick to thin slice CT images (v1.1). *PhysioNet* 2020. doi:10.13026/9cft-hg92
4. Kuo W, Häne C, Mukherjee P, Malik J, Yuh EL. Expert-level detection of acute intracranial hemorrhage on head computed tomography using deep learning. *PNAS* 2019;116(45):22737–45. doi:10.1073/pnas.1908021116
5. Lee H, et al. An explainable deep-learning algorithm for the detection of acute intracranial haemorrhage from small datasets. *Nat Biomed Eng* 2019;3:173–82. doi:10.1038/s41551-018-0324-9
6. Ye H, et al. Precise diagnosis of intracranial hemorrhage and subtypes using a three-dimensional joint convolutional and recurrent neural network. *Eur Radiol* 2019;29(11):6191–201. doi:10.1007/s00330-019-06163-2
7. Burduja M, Ionescu RT, Verga N. Accurate and efficient intracranial hemorrhage detection and subtype classification in 3D CT scans with convolutional and long short-term memory neural networks. *Sensors* 2020;20(19):5611. doi:10.3390/s20195611
8. Wang X, et al. A deep learning algorithm for automatic detection and classification of acute intracranial hemorrhages in head CT scans. *NeuroImage Clin* 2021;32:102785. doi:10.1016/j.nicl.2021.102785
9. Arbabshirani MR, et al. Advanced machine learning in action: identification of intracranial hemorrhage on computed tomography scans of the head with clinical workflow integration. *npj Digit Med* 2018;1:9. doi:10.1038/s41746-017-0015-z
10. Zech JR, et al. Variable generalization performance of a deep learning model to detect pneumonia in chest radiographs: a cross-sectional study. *PLoS Med* 2018;15(11):e1002683. doi:10.1371/journal.pmed.1002683
11. Varoquaux G, Cheplygina V. Machine learning for medical imaging: methodological failures and recommendations for the future. *npj Digit Med* 2022;5:48. doi:10.1038/s41746-022-00592-y
12. Guo C, Pleiss G, Sun Y, Weinberger KQ. On calibration of modern neural networks. *ICML* 2017 (PMLR 70).
13. Ovadia Y, et al. Can you trust your model's uncertainty? Evaluating predictive uncertainty under dataset shift. *NeurIPS* 2019. arXiv:1906.02530
14. Selvaraju RR, et al. Grad-CAM: visual explanations from deep networks via gradient-based localization. *ICCV* 2017.
15. Saporta A, et al. Benchmarking saliency methods for chest X-ray interpretation. *Nat Mach Intell* 2022. doi:10.1038/s42256-022-00536-x
16. Ilse M, Tomczak JM, Welling M. Attention-based deep multiple instance learning. *ICML* 2018.
17. Hochreiter S, Schmidhuber J. Long short-term memory. *Neural Comput* 1997;9(8):1735–80.
18. Schuster M, Paliwal KK. Bidirectional recurrent neural networks. *IEEE Trans Signal Process* 1997;45(11):2673–81.
19. Vaswani A, et al. Attention is all you need. *NeurIPS* 2017.
20. He K, Zhang X, Ren S, Sun J. Deep residual learning for image recognition. *CVPR* 2016.
21. Dosovitskiy A, et al. An image is worth 16×16 words: transformers for image recognition at scale. *ICLR* 2021; Touvron H, et al. Training data-efficient image transformers & distillation through attention (DeiT). *ICML* 2021.
22. Gal Y, Ghahramani Z. Dropout as a Bayesian approximation: representing model uncertainty in deep learning. *ICML* 2016.
23. Geirhos R, et al. Shortcut learning in deep neural networks. *Nat Mach Intell* 2020;2:665–73.
24. Yüce M, et al. Automatic segmentation and volumetric analysis of intracranial hemorrhages in brain CT images. *Eur J Radiol* 2025;184:111952. doi:10.1016/j.ejrad.2025.111952
25. Oquab M, Darcet T, Moutakanni T, et al. DINOv2: learning robust visual features without supervision. *TMLR* 2024. arXiv:2304.07193
26. Baharoon M, Qureshi W, Ouyang J, et al. Evaluating general purpose vision foundation models for medical image analysis: an experimental study of DINOv2 on radiology benchmarks. arXiv:2312.02366, 2023.
27. Clark K, Luong M-T, Le QV, Manning CD. ELECTRA: pre-training text encoders as discriminators rather than generators. *ICLR* 2020.
28. Bao H, Dong L, Piao S, Wei F. BEiT: BERT pre-training of image transformers. *ICLR* 2022.

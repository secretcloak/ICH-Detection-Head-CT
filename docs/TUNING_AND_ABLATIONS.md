# BiLSTM tuning and controlled ablations (final experiments)

## Why tune

In the interim run (3 seeds), the CNN–BiLSTM (`proposed_bilstm`) scored **lower than the multi-window CNN** on
both the internal RSNA test set (0.927 vs 0.939 AUROC) and on CQ500 (0.865 vs 0.895). Because it was also worse
*in distribution*, the gap is an optimisation/capacity problem, not only a domain-shift one: the per-epoch logs show
the BiLSTM reaching its best RSNA-validation AUROC around epoch 5 and then over-fitting while the training loss kept
falling. With ~2,100 training scans and a batch of 4 whole scans, a randomly initialised 2-layer BiLSTM trained jointly
with the CNN gets few, noisy updates.

## What is tuned, and how it is chosen

Five configurations, seed 0 only, all with multi-window input + BiLSTM + thickness augmentation (the proposed model):

| config | change vs `proposed_bilstm` | idea |
|---|---|---|
| `tune_lr1e4` | learning rate 3e-4 → 1e-4 | gentler end-to-end training |
| `tune_small` | hidden 128, 1 LSTM layer, dropout 0.5 | less capacity, more regularisation for a small dataset |
| `tune_warm` | start from the trained `mw_cnn` (same seed), 4 epochs, LR 1e-4 for the CNN and 10x for the new layers, CNN frozen for epoch 1 | two-stage training |
| `tune_warm_frozen` | as above but the CNN stays frozen | pure "sequence head on fixed slice features" |
| `tune_warm_small` | `tune_warm` + the small head | both |

**Selection rule (fixed before running):** highest best-epoch RSNA-validation AUROC for "any"; ties within 0.002 go
to the higher mean subtype AUROC. CQ500 is not evaluated during tuning at all, so the external test set cannot leak
into model selection. The winner and the full table are written to `runs/tuning/`.

**Grounding in the literature.**
- Two-stage training (a 2D slice CNN first, then a sequence model over its slice features) is how the strongest
  RSNA-2019 solutions and later papers built CNN+sequence models: Wang et al. 2021 [W] (1st-place RSNA team) and
  Burduja et al. 2020 [B] both train the slice CNN first and the (Bi)LSTM/GRU over slice embeddings afterwards.
- Freezing the pretrained part first and then fine-tuning (and giving new layers a higher learning rate) follows
  ULMFiT's gradual unfreezing and discriminative learning rates [H], and Kumar et al. [K] show that training the new head
  before full fine-tuning ("LP-FT") preserves pretrained features and improves **out-of-distribution** accuracy, which is
  exactly our CQ500 question.
- Lower LR / smaller head with more dropout are standard regularisation checks for small medical datasets.

## Controlled ablations (H1–H3)

After tuning, the winning settings are frozen and each ablation removes **exactly one** component:

| run | multi-window | sequence model | thickness aug | warm start from |
|---|---|---|---|---|
| `tuned_bilstm` | yes | BiLSTM | yes | `mw_cnn` (if the winner uses warm start) |
| `tabl_no_multiwindow` (H1) | **no** | BiLSTM | yes | `cnn_baseline` (the single-window CNN) |
| `tabl_no_sequence` (H2) | yes | **none** | yes | `mw_cnn` |
| `tabl_no_thick_aug` (H3) | yes | BiLSTM | **no** | `mw_cnn` |

All with 3 seeds (0, 1, 2), same epochs, same data. `tabl_no_sequence` gets the same warm start and the same extra
epochs as the tuned model, so any gain of `tuned_bilstm` over it comes from reading across slices, not from extra
training. If the untuned model wins the tuning, the original `abl_*` configs are used instead.

Paired bootstrap tests over the same CQ500 scans (`ich.compare`) are written to `runs/paired_tests.txt`; the H3 test is
also run on the thin-slice CQ500 series, where thickness augmentation should matter most.

## Results (final run, 2026-12-11, 3 seeds; full numbers in `results/final_results_2026-12-11.md`)

- **Tuning winner (RSNA val only):** `tune_warm_small`. It warm-starts from `mw_cnn`, freezes the encoder for 1 epoch,
  uses hidden 128 with 1 BiLSTM layer, and gives the head a ×10 learning rate. RSNA-val AUROC is 0.965, vs 0.957 for the untuned BiLSTM.

| model | RSNA test | CQ500 thick | CQ500 thin | RSNA→CQ500 drop |
|---|---|---|---|---|
| cnn_baseline | 0.926 | 0.872 | 0.852 | 0.054 |
| mw_cnn | 0.939 | 0.895 | 0.867 | 0.044 |
| proposed_bilstm (untuned) | 0.927 | 0.865 | 0.841 | 0.063 |
| **tuned_bilstm** | **0.942** | **0.907** | **0.873** | **0.035** |
| H1: no multi-window | 0.929 | 0.883 | 0.862 | 0.046 |
| H2: no sequence model | 0.939 | 0.898 | 0.858 | 0.041 |
| H3: no thickness aug | 0.939 | 0.901 | 0.867 | 0.038 |

- **H1 is supported:** multi-window input gives a significant gain on all 3 seeds (+0.020 to +0.025 AUROC, p ≤ 0.018).
- **H2 is weak:** the sequence model adds +0.007 to +0.010, which is significant on 1 of 3 seeds.
- **H3 is weak or not supported:** thickness augmentation adds +0.008 / +0.011 / −0.002 on thick (significant on 1 of 3 seeds),
  is similar on thin, and does not reduce the thick→thin drop.
- Tuning mattered: the tuned model beats the untuned BiLSTM on every seed (p ≤ 0.003).

- **Failure analysis by AI-made artefact/mimic labels** (details in `results/final_results_2026-12-11.md`):
  calcification is the clearest weak spot. Final-model AUROC is 0.887 there vs 0.915 without, sensitivity 0.80 vs 0.89, and
  52–69 % of misses have calcification although only 42 % of bleeds do. Artefacts mainly lower specificity (0.72 vs 0.80).
  Scans with incomplete or wrong coverage are worst (AUROC 0.77, n=11). Without multi-window input, specificity on artefact
  scans falls to 0.55. The subgroups are small and the labels are AI-made, so these are descriptive findings.

## DINOv2 extension (2026-12-15, 3 seeds; full numbers in `results/dino_results_2026-12-15.md`)

Question: does a self-supervised foundation-model encoder (DINOv2 ViT-S/14) generalise across sites better than
the ImageNet ResNet-18? Everything else is kept fixed: data, splits, 3-window input, loss, threshold rule, evaluation.
- **Tuning (RSNA val, seed 0):** lr 5e-5 / LLRD 0.75 gave 0.9644, and lr 1.5e-4 / LLRD 0.65 gave 0.9637. That is a tie under the
  fixed 0.002 rule, so the tie-break on mean subtype AUROC (0.9317 vs 0.9291) chose lr 1.5e-4 / LLRD 0.65.

| model | RSNA test | CQ500 thick | CQ500 thin | RSNA→CQ500 drop | spec @90% sens | pointing game | GPU ms/scan |
|---|---|---|---|---|---|---|---|
| mw_cnn (ResNet-18) | 0.939 | 0.895 | 0.867 | 0.044 | 0.753 | 0.274 | 36 |
| tuned_bilstm (ResNet-18) | 0.942 | 0.907 | 0.873 | 0.035 | 0.793 | 0.274 | 38 |
| dino_slice | 0.940 | 0.922 | 0.890 | 0.018 | 0.836 | 0.174 | 173 |
| **dino_bilstm** | **0.950** | **0.938** | **0.906** | **0.012** | **0.872** | 0.172 | 183 |

- DINOv2 beats ResNet-18 in the same head: dino_bilstm vs tuned_bilstm gives +0.024 / +0.035 / +0.035 on CQ500 thick
  (p ≤ 0.018 on every seed) and +0.027 to +0.040 on thin. dino_slice vs mw_cnn is significant on 2 of 3 seeds.
- Most of the gain is in transfer: the RSNA test AUROC rises by only 0.008, but the RSNA→CQ500 drop shrinks from 0.035 to 0.012.
- The sequence head helps more on top of DINOv2 (significant on 2 of 3 seeds) than on top of ResNet-18 (1 of 3).
- Trade-offs: about 5× latency, about 4× training time, and coarser Grad-CAM (pointing game 0.17 vs 0.27), although the top-slice
  hit is similar or better (0.88 vs 0.84).

## Metrics reported for every run

AUROC (any + subtypes, with bootstrap CI), sensitivity/specificity at the RSNA-val threshold for 90 % sensitivity,
ECE and Brier before/after temperature scaling, RSNA→CQ500 and thick→thin AUROC drops, Grad-CAM pointing game and
top-slice hit against BHX boxes, GPU latency and CPU latency (4 threads) per whole scan.

## References

- [B] Burduja M, Ionescu RT, Verga N. Accurate and efficient intracranial hemorrhage detection and subtype
  classification in 3D CT scans with convolutional and long short-term memory neural networks. *Sensors* 2020;20(19):5611.
- [W] Wang X, Shen T, Yang S, et al. A deep learning algorithm for automatic detection and classification of acute
  intracranial hemorrhages in head CT scans. *NeuroImage: Clinical* 2021;32:102785. https://pmc.ncbi.nlm.nih.gov/articles/PMC8377493
- [H] Howard J, Ruder S. Universal Language Model Fine-tuning for Text Classification. *ACL* 2018. https://aclanthology.org/P18-1031/
- [K] Kumar A, Raghunathan A, Jones R, Ma T, Liang P. Fine-Tuning can Distort Pretrained Features and Underperform
  Out-of-Distribution. *ICLR* 2022. https://arxiv.org/abs/2202.10054
- [O] Oquab M, et al. DINOv2: learning robust visual features without supervision. *TMLR* 2024. arXiv:2304.07193
- [Ba] Baharoon M, et al. Evaluating general purpose vision foundation models for medical image analysis: DINOv2 on radiology benchmarks. arXiv:2312.02366, 2023.
- [C] Clark K, et al. ELECTRA. *ICLR* 2020 (layer-wise learning-rate decay); Bao H, et al. BEiT. *ICLR* 2022.

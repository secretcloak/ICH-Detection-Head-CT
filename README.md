# Robust intracranial haemorrhage detection on head CT across countries and scanners

CS 419 Deep Learning semester project. Research-only triage aid, **not a medical device**.

**Research question.** Do multi-window CT input, across-slice sequence modelling (CNN–BiLSTM) and
physics-based slice-thickness augmentation improve the accuracy, calibration and robustness of an ICH detector
trained on RSNA (USA/Brazil) when it is tested on unseen South Asian scans (CQ500, India), including thin-slice
reconstructions? See [docs/DESIGN_RATIONALE.md](docs/DESIGN_RATIONALE.md) for the full argument and references.

## Results at a glance
Open **[`notebooks/ICH_Results_Walkthrough.ipynb`](notebooks/ICH_Results_Walkthrough.ipynb)**. It walks through the data, the method and every result with explanations and graphs, and it
has already been run, so all outputs are visible on GitHub without running anything. It reads only the small result
files in `results/raw/` and `labelling/`.

| Model (CQ500 thick, external) | AUROC (mean ± sd, 3 seeds) |
|---|---|
| CNN baseline (1 window) | 0.872 ± 0.021 |
| Multi-window CNN | 0.895 ± 0.004 |
| CNN–BiLSTM, default settings | 0.865 ± 0.030 |
| CNN–BiLSTM, tuned (final ResNet-18 model) | 0.907 ± 0.010 |
| **DINOv2 ViT-S/14 + BiLSTM (extension)** | **0.938 ± 0.011** |

**Bleed segmentation (extension).** U-Net decoder on the fine-tuned ResNet-18 encoder: Dice (any bleed) 0.472 ± 0.015 on the
BHSD test set (96 volumes) and 0.581 ± 0.025 on external Seg-CQ500 (50 volumes). Instance F1 at 3D IoU 0.1 on BHSD:
Mask R-CNN 0.345 (seed 0) vs U-Net 0.274 ± 0.006; on Seg-CQ500 0.397 vs 0.386 (no significant difference). About half of the
reference bleeds, mostly tiny subarachnoid fragments, are missed by both. Details: [`results/segmentation_results_2026-12-23.md`](results/segmentation_results_2026-12-23.md).

Full tables, paired tests and subgroup results: [`results/final_results_2026-12-11.md`](results/final_results_2026-12-11.md)
and [`docs/TUNING_AND_ABLATIONS.md`](docs/TUNING_AND_ABLATIONS.md); DINOv2 extension: [`results/dino_results_2026-12-15.md`](results/dino_results_2026-12-15.md);
DINOv2 subgroups: `results/subgroups_2026-12-23/`; segmentation raw outputs: `results/segmentation_2026-12-24/`.

## Repository map
| Path | What it does |
|------|--------------|
| `ich/data.py` | DICOM → HU, scan rebuilding by z-position, CT windows, RSNA/CQ500/BHX label parsing |
| `scripts/preprocess.py` | Curates RSNA (patient-level split, subset) and CQ500 (series choice, majority vote) into `cache/` |
| `scripts/freeze_splits.py` | Freezes evaluation splits with a SHA-256 and checks patient leakage |
| `scripts/auto_label.py` | Automatic artefact heuristic used as a second opinion on our labels |
| `scripts/labelling.py` | Artefact/mimic labelling tools: contact sheets, Cohen's κ, adjudication |
| `ich/augment.py` | Slice-thickness augmentation (partial-volume averaging / thin-slice noise), spatial augmentation |
| `ich/dataset.py` | One item = one whole scan padded to 40 slices |
| `ich/models.py` | ResNet-18 / EfficientNet / timm-ViT / Hugging Face DINOv2 encoder + none / BiLSTM / transformer across slices + attention-MIL pooling |
| `ich/experiments.py` | The experiment grid: baselines, proposed model, ablations |
| `ich/train.py` | Training (AMP, OneCycle, slice + scan BCE) |
| `ich/evaluate.py` | AUROC + bootstrap CI, sens/spec at a fixed ≥90%-sensitivity threshold, ECE/Brier ± temperature scaling, cross-dataset drop, Grad-CAM pointing game, latency, subgroups |
| `ich/compare.py` | Paired bootstrap test between two experiments on the same scans |
| `ich/tune.py` | BiLSTM hyper-parameter search on RSNA validation only |
| `scripts/kaggle_final.py` | Final Kaggle run: tuning → tuned model + ablations × 3 seeds → tables, tests, failure analysis |
| `scripts/kaggle_hf.py` | Kaggle driver for the DINOv2 (Hugging Face ViT) extension runs |
| `ich/run_all.py` | Runs experiments × seeds (resumable), aggregates `summary.md`, reliability diagram |
| `ich/failure_analysis.py` | Most-confident FN/FP galleries with Grad-CAM + MC-dropout, error rates by attribute |
| `ich/subgroups.py` | Per-subgroup AUROC / sensitivity / specificity over seeds (artefact, mimic, reader-agreement groups) |
| `ich/headcrop.py` | Head-crop test: crop to the head, re-evaluate, keep only if RSNA-validation AUROC does not drop |
| `scripts/preprocess_bhsd.py`, `scripts/preprocess_segcq500.py` | Prepare the BHSD and Seg-CQ500 segmentation volumes |
| `ich/seg.py`, `ich/train_seg.py` | U-Net decoder on the classifier encoder (frozen or fine-tuned) and its training |
| `ich/maskrcnn.py` | Mask R-CNN (R50-FPN v2) on slices, with detections linked across slices into 3D bleeds |
| `ich/instances.py`, `ich/seg_metrics.py`, `ich/eval_instances.py`, `ich/seg_failures.py` | 3D bleed instances, Dice / instance F1 / AP / PQ, paired bootstrap, error types |
| `scripts/kaggle_seg.py` | Kaggle driver for the segmentation runs |
| `app/app.py`, `ich/seg_app.py` | Gradio prototype: upload an unseen CT → probability, uncertainty, slice curve, heatmaps; with `--seg-run` also bleed outlines with subtype and estimated volume |
| `notebooks/kaggle_interim_run.ipynb` | The Kaggle notebook as run for the interim results (T4 GPU), with its saved outputs: training logs, metrics, results table, paired tests |
| `notebooks/kaggle_pipeline.ipynb` | Everything above in order, for a free Kaggle GPU |
| `tests/make_synthetic.py` | Fake DICOM datasets used **only** to check that the code runs end to end |
| `docs/` | Design rationale (with references) and datasheet, tuning and ablation notes |

## Getting the data
1. **RSNA**: join the Kaggle competition *RSNA Intracranial Hemorrhage Detection* and accept its rules. On Kaggle
   you can attach it to a notebook without downloading 450 GB.
2. **CQ500**: download from Qure.ai's CQ500 page (linked from Chilamkurthy et al., *Lancet* 2018). Check and cite
   its licence. Upload the zips plus `reads.csv` as a **private** Kaggle dataset, or unzip and preprocess it on
   Colab and upload only `cache/` (a few GB).
3. **BHX boxes**: PhysioNet `bhx-brain-bounding-box` v1.1 (CC BY-SA 4.0, open access). Use
   `2_Extrapolation_to_All_Series.csv`, which covers whichever CQ500 series is chosen. `1_Initial_Manual_Labeling.csv`
   holds only the hand-drawn boxes, if you want a stricter check.

## Running
```bash
pip install -r requirements.txt
python scripts/preprocess.py rsna  --dicom-dir RSNA/stage_2_train --labels RSNA/stage_2_train.csv --out cache --n-scans 3000
python scripts/preprocess.py cq500 --dicom-dir CQ500 --reads CQ500/reads.csv --bhx BHX.csv --out cache
python scripts/freeze_splits.py --cache cache
PYTHONPATH=. python -m ich.run_all --cache cache --out runs --exps all --seeds 0 1 2
PYTHONPATH=. python -m ich.compare --runs runs --a abl_no_sequence --b proposed_bilstm
PYTHONPATH=. python -m ich.failure_analysis --run runs/proposed_bilstm_s0
python app/app.py --run runs/proposed_bilstm_s0                       # add --seg-run runs_seg/seg_ft_s0 for outlines
python app/app.py --run runs/tuned_bilstm_s0 --scans demo_scans --open   # pick prepared scans from a list
```
Smoke test without real data (CPU, a few minutes; the numbers mean nothing):
```bash
python tests/make_synthetic.py synth && bash tests/smoke_test.sh
```

## Live demo
The trained weights (`runs/tuned_bilstm_s0`) and the prepared CQ500 demo scans (`demo_scans/`) are too large for this
repository, so they are supplied separately as **`ICH_Demo.zip` (about 174 MB)**, which holds the app, the weights and the
demo scans. On Windows: unzip it to a short path such as `C:\ICH_Demo` and double-click [`Start_Demo.bat`](Start_Demo.bat)
(the first start installs [`requirements-demo.txt`](requirements-demo.txt) and needs internet).

## Compute budget (free Kaggle T4)
About 3,000 RSNA scans × 8 experiments × 3 seeds = 24 runs of about 20–40 minutes each, so about 10–15 GPU
hours over two or three sessions. Runs resume automatically. For the **interim**, run only `cnn_baseline`,
`mw_cnn` and `proposed_bilstm` with seed 0.

## Honesty rules (handout §8)
Every reported number was produced by these scripts on the real data; `runs/*/metrics.json`, `config.json` and
the checkpoints are the evidence. The synthetic smoke test exists only to prove the code runs.

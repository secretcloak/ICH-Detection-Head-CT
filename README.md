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

Interim stage: tuning and ablations of the CNN–BiLSTM are in progress.

## Repository map
| Path | What it does |
|------|--------------|
| `ich/data.py` | DICOM → HU, scan rebuilding by z-position, CT windows, RSNA/CQ500/BHX label parsing |
| `scripts/preprocess.py` | Curates RSNA (patient-level split, subset) and CQ500 (series choice, majority vote) into `cache/` |
| `scripts/freeze_splits.py` | Freezes evaluation splits with a SHA-256 and checks patient leakage |
| `scripts/auto_label.py` | Automatic artefact heuristic used as a second opinion on our labels |
| `scripts/labelling.py` | Your artefact/mimic annotation: contact sheets, two-annotator Cohen's κ, adjudication |
| `ich/augment.py` | Slice-thickness augmentation (partial-volume averaging / thin-slice noise), spatial augmentation |
| `ich/dataset.py` | One item = one whole scan padded to 40 slices |
| `ich/models.py` | ResNet-18 / EfficientNet / timm-ViT encoder + none / BiLSTM / transformer across slices + attention-MIL pooling |
| `ich/experiments.py` | The experiment grid: baselines, proposed model, ablations |
| `ich/train.py` | Training (AMP, OneCycle, slice + scan BCE) |
| `ich/evaluate.py` | AUROC + bootstrap CI, sens/spec at a fixed ≥90%-sensitivity threshold, ECE/Brier ± temperature scaling, cross-dataset drop, Grad-CAM pointing game, latency, subgroups |
| `ich/compare.py` | Paired bootstrap test between two experiments on the same scans |
| `ich/run_all.py` | Runs experiments × seeds (resumable), aggregates `summary.md`, reliability diagram |
| `ich/failure_analysis.py` | Most-confident FN/FP galleries with Grad-CAM + MC-dropout, error rates by attribute |
| `app/app.py` | Gradio prototype: upload an unseen CT → probability, uncertainty, slice curve, heatmaps |
| `notebooks/kaggle_interim_run.ipynb` | The Kaggle notebook as run for the interim results (T4 GPU), with its saved outputs: training logs, metrics, results table, paired tests |
| `notebooks/kaggle_pipeline.ipynb` | Everything above in order, for a free Kaggle GPU |
| `tests/make_synthetic.py` | Fake DICOM datasets used **only** to check that the code runs end to end |
| `docs/` | Design rationale (with references) and datasheet |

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
python app/app.py --run runs/proposed_bilstm_s0
```
Smoke test without real data (CPU, a few minutes; the numbers mean nothing):
```bash
python tests/make_synthetic.py synth && bash tests/smoke_test.sh
```

## Compute budget (free Kaggle T4)
About 3,000 RSNA scans × 8 experiments × 3 seeds = 24 runs of about 20–40 minutes each, so about 10–15 GPU
hours over two or three sessions. Runs resume automatically. For the **interim**, run only `cnn_baseline`,
`mw_cnn` and `proposed_bilstm` with seed 0.

## Honesty rules (handout §8)
Report only numbers produced by these scripts on the real data. Keep `runs/*/metrics.json`, `config.json` and
the checkpoints; they are your evidence. The synthetic smoke test exists only to prove the code runs.

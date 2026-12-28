# Final run results (Kaggle notebook ich-final-tune-ablate, Version 1)

Transcribed from the run log on 2026-12-11. Run: "Successfully ran in 20450.9s" (T4 x2). These are real numbers from the run; full files are in runs_final.zip in the notebook output.
Values are mean ± std over 3 seeds (0, 1, 2). Test sets: RSNA held-out test, CQ500 thick and thin (external, never used for tuning or selection).

## Tuning (seed 0, RSNA validation only)

| config | best epoch / epochs | val AUROC (any) | val mean subtype AUROC | train min |
|---|---|---|---|---|
| **tune_warm_small (winner)** | 4/4 | **0.9650** | 0.9081 | 12.5 |
| tune_warm_frozen | 4/4 | 0.9611 | 0.9044 | 11.9 |
| tune_warm | 2/4 | 0.9605 | 0.9155 | 12.6 |
| proposed_bilstm (untuned reference) | 8/8 | 0.9570 | 0.9020 | 24.6 |
| tune_small | 7/8 | 0.9539 | 0.8936 | 25.2 |
| tune_lr1e4 | 4/8 | 0.9491 | 0.8968 | 25.3 |

Winner overrides: warm start from mw_cnn, 4 epochs, lr 1e-4, head LR x10, encoder frozen for epoch 1, hidden 128, 1 BiLSTM layer (dropout as in tune_warm_small).

## Main table

| model | RSNA test AUROC | CQ500 thick AUROC | CQ500 thin AUROC | CQ500 thick subtype mean | sens | spec | ECE raw | ECE temp | Brier temp | drop RSNA→CQ500 | drop thick→thin | pointing game | top-slice hit | GPU ms | CPU ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cnn_baseline | 0.926±0.002 | 0.872±0.021 | 0.852±0.018 | 0.841±0.023 | 0.859±0.032 | 0.676±0.027 | 0.139±0.015 | 0.075±0.010 | 0.143±0.010 | 0.054±0.020 | 0.020±0.005 | 0.268±0.014 | 0.806±0.009 | 35.8 | 1135 |
| mw_cnn | 0.939±0.003 | 0.895±0.004 | 0.867±0.006 | 0.859±0.010 | 0.856±0.005 | 0.753±0.032 | 0.120±0.008 | 0.061±0.005 | 0.128±0.003 | 0.044±0.006 | 0.028±0.002 | 0.274±0.084 | 0.861±0.004 | 35.9 | 1113 |
| proposed_bilstm (untuned) | 0.927±0.004 | 0.865±0.030 | 0.841±0.033 | 0.843±0.023 | 0.840±0.033 | 0.674±0.073 | 0.117±0.011 | 0.075±0.020 | 0.145±0.019 | 0.063±0.028 | 0.024±0.003 | 0.274±0.106 | 0.814±0.026 | 38.9 | 1126 |
| **tuned_bilstm (final model)** | **0.942±0.003** | **0.907±0.010** | **0.873±0.008** | **0.876±0.005** | 0.850±0.014 | **0.793±0.022** | 0.112±0.007 | 0.072±0.018 | **0.123±0.010** | **0.035±0.007** | 0.033±0.002 | 0.274±0.047 | 0.840±0.043 | 38.1 | 1137 |
| ablation: no multi-window | 0.929±0.005 | 0.883±0.010 | 0.862±0.011 | 0.855±0.018 | 0.891±0.022 | 0.654±0.068 | 0.095±0.011 | 0.064±0.006 | 0.136±0.006 | 0.046±0.011 | 0.022±0.002 | 0.255±0.033 | 0.830±0.022 | 38.2 | 1157 |
| ablation: no slice-sequence model | 0.939±0.006 | 0.898±0.009 | 0.858±0.012 | 0.870±0.009 | 0.834±0.023 | 0.786±0.038 | 0.094±0.007 | 0.056±0.003 | 0.124±0.006 | 0.041±0.003 | 0.040±0.004 | 0.264±0.078 | 0.851±0.004 | 35.8 | 1143 |
| ablation: no thickness aug | 0.939±0.004 | 0.901±0.003 | 0.867±0.004 | 0.862±0.011 | 0.848±0.017 | 0.776±0.006 | 0.146±0.009 | 0.073±0.012 | 0.130±0.005 | 0.038±0.002 | 0.034±0.006 | 0.246±0.040 | 0.857±0.007 | 38.2 | 1141 |

Sens/spec at the threshold fixed for 90% sensitivity on RSNA validation. Latency is per scan (median); CPU uses 4 threads.

## Paired bootstrap tests, CQ500 thick (B − A in AUROC, per seed; 95% CI; one-sided p that B is not better)

| B vs A | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| tuned vs no multi-window | +0.020 [0.001, 0.038] p=0.018 | +0.024 [0.003, 0.046] p=0.014 | +0.025 [0.005, 0.045] p=0.010 |
| tuned vs no sequence | +0.007 [-0.004, 0.018] p=0.108 | +0.010 [-0.000, 0.022] p=0.030 | +0.009 [-0.007, 0.025] p=0.155 |
| tuned vs no thickness aug | +0.008 [-0.004, 0.020] p=0.091 | +0.011 [-0.000, 0.024] p=0.028 | -0.002 [-0.017, 0.013] p=0.612 |
| tuned vs untuned BiLSTM | +0.035 [0.014, 0.058] p=0.002 | +0.025 [0.008, 0.044] p=0.003 | +0.065 [0.039, 0.093] p<0.001 |
| tuned vs mw_cnn | +0.007 [-0.004, 0.019] p=0.104 | +0.021 [0.008, 0.035] p<0.001 | +0.006 [-0.011, 0.024] p=0.226 |
| tuned vs cnn_baseline | +0.018 [0.000, 0.036] p=0.024 | +0.036 [0.015, 0.060] p<0.001 | +0.049 [0.027, 0.072] p<0.001 |
| mw_cnn vs cnn_baseline | +0.011 [-0.005, 0.027] p=0.097 | +0.015 [-0.005, 0.035] p=0.063 | +0.042 [0.023, 0.062] p<0.001 |

No-thickness-aug on CQ500 thin: +0.002 (p=0.39), +0.015 (p=0.031), +0.001 (p=0.44).

## Reading (short)
- The tuned CNN–BiLSTM is the best model on every AUROC column and has the smallest RSNA→CQ500 drop (0.035). It clearly beats the untuned BiLSTM and the single-window baseline on all 3 seeds.
- Multi-window input is the clearest ablation effect (significant on all 3 seeds).
- The slice-sequence model and thickness augmentation give small, mostly non-significant gains (significant on 1 of 3 seeds each). Report them honestly as small effects.
- vs mw_cnn the gain is small (+0.007 to +0.021; significant on 1 of 3 seeds).
- Thickness augmentation does not reduce the thick→thin drop here (0.033 with vs 0.034 without).
- Failure analysis: tuned_bilstm_s0 done (20 FN, 20 FP saved). The mw_cnn_s0 rerun failed (cache path bug, now fixed); the interim mw_cnn failure analysis can be used instead.

## Subgroups by AI-made artefact/mimic labels (CQ500 thick, added 2026-12-12)

Kaggle notebook `ich-artefact-subgroups` (CPU, 41 s). It reads every run's saved `predictions.csv` and splits by `labelling/labels.csv`, with no retraining.
The labels are AI-made (see `labelling/LABELS_README.md`). Values are mean ± sd over 3 seeds; sens/spec use the RSNA-val 90 %-sensitivity threshold.

### Final model (tuned_bilstm)

| subgroup | n | positives | AUROC | sens | spec |
|---|---|---|---|---|---|
| all scans | 443 | 187 | 0.907 ± 0.010 | 0.850 | 0.794 |
| excluding 5 non-head series | 438 | 183 | 0.909 ± 0.011 | 0.856 | 0.796 |
| no artefact | 399 | 169 | 0.907 ± 0.013 | 0.850 | 0.803 |
| any artefact | 44 | 18 | 0.897 ± 0.019 | 0.852 | **0.718** |
| · metal | 17 | 8 | 0.963 ± 0.008 | 0.875 | 0.815 |
| · noise | 12 | 3 | 1.000 (3 pos only) | 1.000 | 0.667 |
| · streak | 4 | 2 | 1.000 (2 pos only) | 1.000 | 0.500 |
| · other (bad coverage) | 11 | 5 | **0.767 ± 0.033** | 0.667 | 0.722 |
| no mimic | 217 | 105 | 0.915 ± 0.006 | 0.886 | 0.783 |
| calcification | 221 | 78 | 0.887 ± 0.014 | **0.795** | 0.807 |
| other mimic (mass, dense vessel/dural) | 5 | 4 | 1.000 (1 neg only) | 1.000 | 0.333 |
| good quality | 413 | 176 | 0.909 ± 0.012 | 0.850 | 0.805 |
| fair or poor quality | 30 | 11 | 0.869 ± 0.039 | 0.848 | 0.667 |

Bootstrap 95 % CI (seed 0): no artefact 0.908 [0.874, 0.937]; any artefact 0.889 [0.779, 0.971];
no mimic 0.915 [0.875, 0.949]; calcification 0.890 [0.832, 0.935]. The CIs overlap heavily, so none of the subgroup gaps is statistically clear.

### Where the final model's errors fall (per seed)

| seed | false positives | with artefact | with calcification | false negatives | with artefact | with calcification |
|---|---|---|---|---|---|---|
| 0 | 48 | 5 | 25 | 31 | 4 | 16 |
| 1 | 52 | 9 | 29 | 27 | 3 | 14 |
| 2 | 58 | 8 | 29 | 26 | 1 | 18 |

Base rates: 10 % of negatives and 10 % of positives have an artefact; 56 % of negatives and 42 % of positives have calcification.

### Same subgroups for every model (AUROC; spec in brackets)

| model | all | no artefact | any artefact | no mimic | calcification | fair/poor quality |
|---|---|---|---|---|---|---|
| cnn_baseline | 0.872 | 0.873 | 0.875 (0.59) | 0.885 | 0.848 | 0.911 |
| mw_cnn | 0.895 | 0.897 | 0.874 (0.62) | 0.906 | 0.874 | 0.864 |
| proposed_bilstm | 0.865 | 0.861 | 0.910 (0.65) | 0.871 | 0.844 | (see notebook) |
| **tuned_bilstm** | **0.907** | **0.907** | 0.897 (0.72) | **0.915** | **0.887** | 0.869 |
| no multi-window | 0.883 | 0.883 | 0.897 (0.55) | 0.890 | 0.864 | 0.903 |
| no sequence | 0.898 | 0.899 | 0.885 (0.71) | 0.905 | 0.882 | 0.852 |
| no thickness aug | 0.901 | 0.903 | 0.878 (0.68) | 0.908 | 0.885 | 0.860 |

### Reading
- **Calcification is the clearest weak spot.** Every model scores lower on scans with calcification (−0.02 to −0.04 AUROC). For the final model, sensitivity there falls to 0.80 (vs 0.89 without), and calcified scans make up 52–69 % of its misses although only 42 % of bleeds have calcification. Calcified scans are not over-represented among its false alarms (50–56 % vs a 56 % base rate). So the dense foci seem to hide real bleeds more than they fake them.
- **Artefacts mainly cost specificity.** Overall AUROC barely changes (0.897 vs 0.907), but specificity drops from 0.80 to 0.72. Metal (mostly dental, below the brain) does not hurt. The worst group is "other" (scans with incomplete or wrong coverage, AUROC 0.77). The 5 non-head series hardly move the overall number (0.907 → 0.909).
- **Multi-window input helps most on artefact scans' specificity.** Without it, specificity on artefact scans is 0.55, vs 0.72 for the final model. This fits the idea that the bone and subdural windows help separate bright artefact from blood.
- **Caveats:** the artefact subgroups are small (noise 12, streak 4), several have only 2–3 positives, and the labels are AI-made. Treat these as descriptive findings, not proven effects.

## DINOv2 extension (added 2026-12-15, notebook ich-dinov2-finetune)

Full tables and tests: `results/dino_results_2026-12-15.md`. These are 3-seed means; the evaluation is identical to the tables above.

| model | RSNA test | CQ500 thick | CQ500 thin | thick subtype mean | spec | Brier temp | drop RSNA→CQ500 | pointing game | GPU ms |
|---|---|---|---|---|---|---|---|---|---|
| dino_slice | 0.940±0.007 | 0.922±0.014 | 0.890±0.017 | 0.908±0.030 | 0.836±0.035 | 0.123±0.023 | 0.018±0.008 | 0.174±0.052 | 173 |
| **dino_bilstm** | **0.950±0.006** | **0.938±0.011** | **0.906±0.005** | **0.929±0.006** | **0.872±0.008** | **0.097±0.009** | **0.012±0.009** | 0.172±0.030 | 183 |

dino_bilstm vs tuned_bilstm on CQ500 thick: +0.024 [0.002, 0.048] p=0.018, +0.035 [0.016, 0.056] p<0.001, +0.035 [0.014, 0.060] p<0.001.
Now the best model; the AI-label subgroup analysis above was run for the ResNet models only.


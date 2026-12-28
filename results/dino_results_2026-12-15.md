# DINOv2 extension results (Kaggle notebook ich-dinov2-finetune, Version 1)

Transcribed from the run log on 2026-12-15. Run time 4.36 h on T4 x2 (log ends with "ALL DONE", then notebook conversion at 15722 s).
These are real numbers from the run; full files are in runs_dino.zip in the notebook output.
Values are mean ± std over 3 seeds (0, 1, 2). Test sets: RSNA held-out test, CQ500 thick and thin (external, never used for tuning or selection).

Model: DINOv2 ViT-S/14 (facebook/dinov2-small, 22.1M parameters, self-supervised on LVD-142M; Oquab et al. 2023),
fine-tuned end to end as the slice encoder (feature = [CLS, mean patch token], 768-d), layer-wise LR decay (Clark et al. 2020; Bao et al. 2022),
same 3-window input, same data, splits, loss, threshold rule and evaluation code as the existing models.
- dino_slice: DINOv2 slice classifier + max/mean pooling over slices (the ViT counterpart of mw_cnn).
- dino_bilstm: DINOv2 encoder warm-started from dino_slice + the tuned BiLSTM head recipe (the ViT counterpart of tuned_bilstm).

## Tuning (seed 0, RSNA validation only)

| recipe | best epoch / epochs | val AUROC (any) | val mean subtype AUROC | train min |
|---|---|---|---|---|
| dino_tune_lr5e5 (lr 5e-5, LLRD 0.75) | 4/8 | 0.9644 | 0.9291 | 63.2 |
| **dino_tune_lr15e5 (lr 1.5e-4, LLRD 0.65), winner** | 7/8 | 0.9637 | **0.9317** | 71.0 |

Selection rule fixed before the run (same as the BiLSTM tuning): highest val AUROC(any); a gap under 0.002 counts as a tie and is broken by mean subtype AUROC. The gap was 0.0007, so lr 1.5e-4 won on subtype AUROC.

## Main table (with the earlier models for comparison, same evaluation)

| model | RSNA test AUROC | CQ500 thick AUROC | CQ500 thin AUROC | CQ500 thick subtype mean | sens | spec | ECE raw | ECE temp | Brier temp | drop RSNA→CQ500 | drop thick→thin | pointing game | top-slice hit | GPU ms | CPU ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cnn_baseline | 0.926±0.002 | 0.872±0.021 | 0.852±0.018 | 0.841±0.023 | 0.859±0.032 | 0.676±0.027 | 0.139±0.015 | 0.075±0.010 | 0.143±0.010 | 0.054±0.020 | 0.020±0.005 | 0.268±0.014 | 0.806±0.009 | 35.8 | 1135 |
| mw_cnn | 0.939±0.003 | 0.895±0.004 | 0.867±0.006 | 0.859±0.010 | 0.856±0.005 | 0.753±0.032 | 0.120±0.008 | 0.061±0.005 | 0.128±0.003 | 0.044±0.006 | 0.028±0.002 | 0.274±0.084 | 0.861±0.004 | 35.9 | 1113 |
| tuned_bilstm | 0.942±0.003 | 0.907±0.010 | 0.873±0.008 | 0.876±0.005 | 0.850±0.014 | 0.793±0.022 | 0.112±0.007 | 0.072±0.018 | 0.123±0.010 | 0.035±0.007 | 0.033±0.002 | 0.274±0.047 | 0.840±0.043 | 38.1 | 1137 |
| dino_slice | 0.940±0.007 | 0.922±0.014 | 0.890±0.017 | 0.908±0.030 | 0.870±0.026 | 0.836±0.035 | 0.144±0.032 | 0.088±0.023 | 0.123±0.023 | 0.018±0.008 | 0.031±0.005 | 0.174±0.052 | 0.879±0.013 | 173.0 | 6554 |
| **dino_bilstm** | **0.950±0.006** | **0.938±0.011** | **0.906±0.005** | **0.929±0.006** | 0.868±0.017 | **0.872±0.008** | 0.098±0.007 | 0.054±0.005 | **0.097±0.009** | **0.012±0.009** | 0.032±0.006 | 0.172±0.030 | 0.883±0.011 | 183.1 | 5484 |

Sens/spec at the threshold fixed for 90% sensitivity on RSNA validation. Latency is per scan (median); CPU uses 4 threads.

## Paired bootstrap tests (B − A in AUROC, per seed; 95% CI; one-sided p that B is not better)

| B vs A (split) | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| dino_slice vs mw_cnn (thick) | +0.034 [0.011, 0.060] p=0.002 | +0.029 [0.006, 0.054] p=0.005 | +0.016 [-0.010, 0.041] p=0.105 |
| dino_bilstm vs tuned_bilstm (thick) | +0.024 [0.002, 0.048] p=0.018 | +0.035 [0.016, 0.056] p<0.001 | +0.035 [0.014, 0.060] p<0.001 |
| dino_bilstm vs dino_slice (thick) | -0.003 [-0.014, 0.007] p=0.714 | +0.026 [0.013, 0.039] p<0.001 | +0.026 [0.010, 0.044] p<0.001 |
| dino_bilstm vs cnn_baseline (thick) | +0.042 [0.016, 0.070] p<0.001 | +0.071 [0.046, 0.100] p<0.001 | +0.084 [0.057, 0.114] p<0.001 |
| dino_bilstm vs tuned_bilstm (thin) | +0.027 [0.004, 0.051] p=0.007 | +0.031 [0.009, 0.054] p=0.002 | +0.040 [0.012, 0.069] p=0.001 |

## Reading (short)
- DINOv2 + BiLSTM is the best model overall: CQ500-thick AUROC 0.938 vs 0.907 for the ResNet-18 + BiLSTM, significant on all 3 seeds and on thin slices too.
- Its RSNA→CQ500 drop is the smallest so far (0.012 vs 0.035). The self-supervised ViT features transfer across scanners and sites better than ImageNet ResNet features. This fits Baharoon et al. 2023 (DINOv2 transfers well to radiology).
- Specificity at the fixed 90%-sensitivity threshold goes up from 0.793 to 0.872, so there are fewer false alarms. Calibration is also better (Brier 0.097, ECE after temperature scaling 0.054).
- The slice-sequence head helps on 2 of 3 seeds (dino_bilstm vs dino_slice). For the ResNet it was not significant.
- Costs: about 5x slower per scan (183 ms GPU, about 5.5 s CPU) and about 4x longer training.
- Weak point: the ViT Grad-CAM pointing game is worse (0.17 vs 0.27), although the top-slice hit is a bit better (0.88 vs 0.84). The model finds the right slice, but its patch-level heatmaps are coarse (16x16 patches) and less exact. Say this in the failure analysis instead of hiding it.
- Failure analysis: dino_bilstm_s0 and dino_slice_s0 done (20 FN and 20 FP each, saved under failures/cq500_thick in runs_dino.zip).

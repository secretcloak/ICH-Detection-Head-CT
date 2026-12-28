# Frozen split file

- `frozen_splits.csv`: one row per scan (scan_id, dataset, split, patient_id, any), 3,886 scans.
- `frozen_splits.sha256`: SHA-256 `930640eae5294dcbc0ac4bc9225ac6986ef65702574d3f2548e752821d749627`.

**This file was regenerated on 25 December 2026 (06:21 UTC, 11:21 PKT).** The copy written during the interim run was not
saved off Kaggle. It was rebuilt with `scripts/freeze_splits.py` from `manifest.csv` in the saved prepared data (ich-cache),
which is the data the models were trained and scored on. The original hash was not kept, so the two hashes cannot be compared.

| Dataset | Split | Scans | Patients | With bleed |
|---|---|---|---|---|
| RSNA | train | 2,104 | 2,035 | 848 |
| RSNA | val | 451 | 432 | 181 |
| RSNA | test | 444 | 434 | 171 |
| CQ500 | thick | 443 | 443 | 187 |
| CQ500 | thin | 444 | 444 | 188 |

Checks:
- No patient appears in more than one RSNA split.
- The non-training scans are exactly the 1,782 scans in the saved prediction files of `cnn_baseline_s0`, `mw_cnn_s0` and
  `tuned_bilstm_s0`, with the same split and the same bleed label for every scan.
- The training rows cannot be checked this way, because predictions were not saved for training scans.

CQ500 thick and thin are two reconstructions of the same patients, so they share patient IDs.

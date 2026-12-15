#!/usr/bin/env bash
# End-to-end smoke test on synthetic DICOMs. Proves the code runs; the metrics are meaningless.
set -euo pipefail
ROOT=${1:-synth}; HERE=$(cd "$(dirname "$0")/.." && pwd)
rm -rf smoke_cache smoke_runs
python "$HERE/scripts/preprocess.py" rsna  --dicom-dir "$ROOT/rsna/stage_2_train" --labels "$ROOT/rsna/stage_2_train.csv" --out smoke_cache --n-scans 40 --workers 2
python "$HERE/scripts/preprocess.py" cq500 --dicom-dir "$ROOT/cq500" --reads "$ROOT/cq500/reads.csv" --bhx "$ROOT/cq500/bhx.csv" --out smoke_cache --workers 2
python "$HERE/scripts/freeze_splits.py" --cache smoke_cache --out smoke_cache/splits
PYTHONPATH="$HERE" python -m ich.run_all --cache smoke_cache --out smoke_runs --exps cnn_baseline proposed_bilstm --seeds 0 \
  --set epochs=1 pretrained=false workers=0 batch_size=2
PYTHONPATH="$HERE" python -m ich.compare --runs smoke_runs --a cnn_baseline --b proposed_bilstm
PYTHONPATH="$HERE" python -m ich.failure_analysis --run smoke_runs/proposed_bilstm_s0 --k 3
python "$HERE/scripts/labelling.py" sheets --cache smoke_cache --out smoke_cache/labelling
echo "SMOKE TEST PASSED"

#!/usr/bin/env bash
# Segmentation smoke test on synthetic data (CPU, a few minutes). Proves the code runs; the numbers mean nothing.
# Uses the synthetic RSNA/CQ500 DICOMs of make_synthetic.py for the classifier side and synthetic BHSD volumes.
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd); export PYTHONPATH="$HERE"
rm -rf seg_smoke && mkdir -p seg_smoke && cd seg_smoke
python "$HERE/tests/make_synthetic.py" synth
python "$HERE/scripts/preprocess.py" rsna  --dicom-dir synth/rsna/stage_2_train --labels synth/rsna/stage_2_train.csv --out cache --n-scans 40 --workers 2
python "$HERE/scripts/preprocess.py" cq500 --dicom-dir synth/cq500 --reads synth/cq500/reads.csv --bhx synth/cq500/bhx.csv --out cache --workers 2
python "$HERE/tests/make_synthetic_bhsd.py" synth/bhsd --n 12 --check
python "$HERE/scripts/preprocess_bhsd.py" --bhsd-dir synth/bhsd --out cache --rsna-manifest cache/manifest.csv
# a tiny "tuned" classifier to start from
python -m ich.train --cache cache --exp tuned_bilstm --seed 0 --out runs \
  --set epochs=1 pretrained=false workers=0 batch_size=2 init_exp=null freeze_encoder_epochs=0 2>/dev/null \
  || python -m ich.train --cache cache --exp proposed_bilstm --seed 0 --out runs --set epochs=1 pretrained=false workers=0 batch_size=2
INIT=$(ls runs | head -1 | sed 's/_s0$//')
for EXP in seg_frozen seg_mtl_l1; do
  python -m ich.train_seg --cache cache --runs runs --exp $EXP --seed 0 --out runs_seg \
    --set init_exp=\"$INIT\" epochs=2 freeze_encoder_epochs=1 steps_per_epoch=3 batch_size=4 cls_batch_size=2 workers=0
done
python - <<'PY'
import pandas as pd, torch
from ich.seg import load_seg_checkpoint
from ich.seg_metrics import cq500_box_localisation, evaluate_bhsd
m, cfg = load_seg_checkpoint("runs_seg/seg_mtl_l1_s0/best.pt")
ms = pd.read_csv("cache/manifest_seg.csv"); man = pd.read_csv("cache/manifest.csv")
s, _ = evaluate_bhsd(m, ms[ms.split == "test"], "cache", torch.device("cpu"), progress=False)
print("BHSD test", {k: round(v, 3) for k, v in s.items() if isinstance(v, float)})
cq = man[man.dataset == "cq500"]; boxes = pd.read_csv("cache/cq500_boxes.csv")
print("CQ500 boxes", cq500_box_localisation(m, cq, boxes, "cache", torch.device("cpu"), progress=False))
PY
echo "SEGMENTATION SMOKE TEST PASSED"

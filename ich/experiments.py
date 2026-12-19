"""The experiment grid. Each entry is a set of overrides on the defaults in train.py."""
import json
from pathlib import Path

EXPERIMENTS = {
    # main comparison
    "cnn_baseline":       dict(multiwindow=False, seq="none",        thickness_aug=False),
    "mw_cnn":             dict(multiwindow=True,  seq="none",        thickness_aug=False),
    "mw_vit":             dict(multiwindow=True,  seq="none",        thickness_aug=False, encoder="timm:deit_tiny_patch16_224"),
    "proposed_bilstm":    dict(multiwindow=True,  seq="bilstm",      thickness_aug=True),
    # ablations: proposed model minus one component each (untuned hyper-parameters)
    "abl_no_multiwindow": dict(multiwindow=False, seq="bilstm",      thickness_aug=True),
    "abl_no_sequence":    dict(multiwindow=True,  seq="none",        thickness_aug=True),
    "abl_no_thick_aug":   dict(multiwindow=True,  seq="bilstm",      thickness_aug=False),
    # alternative sequence model
    "alt_transformer":    dict(multiwindow=True,  seq="transformer", thickness_aug=True),
}
CORE = ["cnn_baseline", "mw_cnn", "proposed_bilstm", "abl_no_multiwindow", "abl_no_sequence", "abl_no_thick_aug"]

# ---- BiLSTM tuning (seed 0 only, selected on RSNA validation AUROC; CQ500 is never looked at) ----------------
# proposed_bilstm (already trained in the interim run) is the untuned reference.
_P = EXPERIMENTS["proposed_bilstm"]
_WARM = dict(init_exp="mw_cnn", epochs=4, lr=1e-4, head_lr_mult=10.0)   # two-stage: start from the trained slice CNN
TUNING = {
    "tune_lr1e4":       dict(_P, lr=1e-4),                                                   # lower LR, end to end
    "tune_small":       dict(_P, hidden=128, seq_layers=1, dropout=0.5),                     # less capacity, more dropout
    "tune_warm":        dict(_P, **_WARM, freeze_encoder_epochs=1),                          # warm start, 1 frozen epoch
    "tune_warm_frozen": dict(_P, **_WARM, freeze_encoder_epochs=99),                         # warm start, CNN frozen
    "tune_warm_small":  dict(_P, **_WARM, freeze_encoder_epochs=1, hidden=128, seq_layers=1, dropout=0.5),
}
EXPERIMENTS.update(TUNING)

# ---- Tuned model and its controlled ablations ----------------------------------------------------------------
# ich/tuned.json is written by ich.tune: the winning config's overrides relative to proposed_bilstm ({} if the
# untuned model won). Each ablation removes exactly one component and keeps every tuned setting.
_TUNED_FILE = Path(__file__).with_name("tuned.json")
TUNED = json.loads(_TUNED_FILE.read_text())["overrides"] if _TUNED_FILE.exists() else None
FINAL = ["tuned_bilstm", "tabl_no_multiwindow", "tabl_no_sequence", "tabl_no_thick_aug"]
if TUNED is not None:
    _T = dict(_P, **TUNED)
    _no_mw = dict(_T, multiwindow=False)
    if _T.get("init_exp") == "mw_cnn":          # a single-window model warm-starts from the single-window CNN
        _no_mw["init_exp"] = "cnn_baseline"
    EXPERIMENTS.update({
        "tuned_bilstm":        _T,
        "tabl_no_multiwindow": _no_mw,
        "tabl_no_sequence":    dict(_T, seq="none"),
        "tabl_no_thick_aug":   dict(_T, thickness_aug=False),
    })
    if not TUNED:   # the untuned model won: its ablations are the original abl_* configs, nothing to retrain
        FINAL = ["proposed_bilstm", "abl_no_multiwindow", "abl_no_sequence", "abl_no_thick_aug"]

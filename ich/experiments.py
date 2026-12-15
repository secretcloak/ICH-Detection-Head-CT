"""The experiment grid. Each entry is a set of overrides on the defaults in train.py."""
EXPERIMENTS = {
    # main comparison
    "cnn_baseline":       dict(multiwindow=False, seq="none",        thickness_aug=False),
    "mw_cnn":             dict(multiwindow=True,  seq="none",        thickness_aug=False),
    "mw_vit":             dict(multiwindow=True,  seq="none",        thickness_aug=False, encoder="timm:deit_tiny_patch16_224"),
    "proposed_bilstm":    dict(multiwindow=True,  seq="bilstm",      thickness_aug=True),
    # ablations: proposed model minus one component each
    "abl_no_multiwindow": dict(multiwindow=False, seq="bilstm",      thickness_aug=True),
    "abl_no_sequence":    dict(multiwindow=True,  seq="none",        thickness_aug=True),
    "abl_no_thick_aug":   dict(multiwindow=True,  seq="bilstm",      thickness_aug=False),
    # alternative sequence model
    "alt_transformer":    dict(multiwindow=True,  seq="transformer", thickness_aug=True),
}
CORE = ["cnn_baseline", "mw_cnn", "proposed_bilstm", "abl_no_multiwindow", "abl_no_sequence", "abl_no_thick_aug"]

"""Reuse all ten cached ERP orientations for training; evaluation always uses view 0."""
import json
from pathlib import Path
from .paths import portable_path

NAME = "yaw"
TRAIN_VIEWS = tuple(range(10))
EVAL_VIEWS = (0,)


def relative_path(dataset_root, sample_id, view, yaw_dir=None):
    if view not in TRAIN_VIEWS:
        raise ValueError("Yaw ID must be 0..9")
    if view == 0:
        from .data import cache_paths
        return cache_paths(dataset_root, sample_id, 'equirectangular')[0]
    root = portable_path(yaw_dir) if yaw_dir else portable_path(dataset_root)/'yaw_views'/NAME
    return root/sample_id/f"yaw_{view:02d}.png"


def load_angles(dataset_root, yaw_dir=None):
    p=(portable_path(yaw_dir) if yaw_dir else portable_path(dataset_root)/'yaw_views'/NAME)/'manifest.json'
    meta=json.loads(p.read_text(encoding="utf-8"))
    angles={int(k):int(v) for k,v in meta["angles_degrees"].items()}
    if set(angles)!=set(range(10)) or angles[0]!=0 or set(angles.values())!=set(range(0,360,36)):
        raise ValueError("Yaw manifest must contain ten unique 36-degree orientations")
    return angles, meta

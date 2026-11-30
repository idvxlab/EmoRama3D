"""Configuration for the EmoRama3D experiments."""
import copy
import json
from pathlib import Path
from .paths import portable_path

from .constants import DEFAULT_TRAINING_SEEDS, PROTOCOL_VERSION, SUPERVISION_WEIGHTS

DEFAULT_CONFIG = {
    "protocol": PROTOCOL_VERSION,
    "project_root": ".",
    "paths": {
        "distributions": "data/emorama3d/Emotion",
        "dataset_root": "data/emorama3d",
        "yaw_dir": "cache/yaw",
        "runs_dir": "outputs",
        "split_manifest": "cache/split_manifest.json",
        "reference_split_manifest": "splits/scene_5fold.json",
    },
    "split": {"num_folds": 5, "validation_fraction": 0.125, "seed": 20260916,
              "training_seeds": list(DEFAULT_TRAINING_SEEDS)},
    "data": {"expected_raters": 13},
    "models": {
        "siglip": {"model_id": "google/siglip2-base-patch16-224", "hidden_dim": 512, "dropout": 0.2},
        "qwen": {"model_id": "Qwen/Qwen3-VL-8B-Instruct", "load_in_4bit": True,
                 "lora_rank": 16, "lora_alpha": 32, "lora_dropout": 0.05, "top_language_layers": 8},
    },
    "training": {
        "supervision": "full", "input_kind": "cubemap", "augmentation": "original", "fixed_epochs": False,
        "batch_size": 2, "effective_batch_size": 8, "num_workers": 0,
        "head_lr": 1e-4, "adapter_lr": 2e-5, "siglip_lr": 1e-3,
        "weight_decay": 0.01, "siglip_weight_decay": 1e-4,
        "max_epochs": 30, "siglip_max_epochs": 200, "patience": 5, "siglip_patience": 20,
        "warmup_fraction": 0.1, "gradient_clip": 1.0,
        "loss_weights": {"mean": 1.0, "variance": 0.25, "emotion": 1.0,
                         "auxiliary": 0.25, "dist": 0.1, "top3": 0.1},
    },
}


def deep_update(base, override):
    for key, value in override.items():
        if key not in base:
            raise ValueError(f"Unknown configuration key: {key}")
        if isinstance(base[key], dict):
            if not isinstance(value, dict):
                raise ValueError(f"Expected mapping: {key}")
            deep_update(base[key], value)
        else:
            base[key] = value


def load_config(path=None, project_root=None):
    c = copy.deepcopy(DEFAULT_CONFIG)
    path = portable_path(path).resolve() if path else None
    if path:
        import yaml
        deep_update(c, yaml.safe_load(path.read_text(encoding="utf-8")) or {})
    root = portable_path(project_root) if project_root else portable_path(c["project_root"])
    if not root.is_absolute():
        root = (path.parent if path else Path.cwd()) / root
    root = root.resolve()
    c["project_root"] = str(root)
    for key, value in c["paths"].items():
        p = portable_path(value)
        c["paths"][key] = str(p if p.is_absolute() else root / p)
    for values in c["models"].values():
        values["model_id"] = portable_path(values["model_id"]).as_posix()
        if values["model_id"].startswith("models/"):
            values["model_id"] = str(root / values["model_id"])
    validate_config(c)
    return c


def validate_config(c):
    import math
    if c["protocol"] != PROTOCOL_VERSION or c["split"]["training_seeds"] != list(DEFAULT_TRAINING_SEEDS):
        raise ValueError("Only emorama3d and seeds [42, 677, 3407] are allowed")
    if c["split"]["num_folds"] != 5 or c["data"]["expected_raters"] != 13:
        raise ValueError("Protocol requires 5 folds and 13 raters per sample")
    t = c["training"]
    arm = t["supervision"]
    if arm not in SUPERVISION_WEIGHTS:
        raise ValueError("Unknown supervision strategy")
    if any(t["loss_weights"][k] != v for k, v in SUPERVISION_WEIGHTS[arm].items()):
        raise ValueError(f"Fixed protocol weights required for {arm}: {SUPERVISION_WEIGHTS[arm]}")
    if t["input_kind"] not in ("cubemap", "equirectangular"):
        raise ValueError("Unknown input_kind")
    if t["augmentation"] not in ("original", "repeat10", "yaw10"):
        raise ValueError("Unknown augmentation")
    if t["augmentation"] != "original" and (t["input_kind"] != "equirectangular" or not t["fixed_epochs"]):
        raise ValueError("Repeat/Yaw require ERP and fixed epochs to match training budgets")
    if t["batch_size"] < 1 or t["effective_batch_size"] % t["batch_size"] or t["effective_batch_size"] < t["batch_size"]:
        raise ValueError("effective_batch_size must be a positive multiple of batch_size")
    if any(not math.isfinite(v) or v < 0 for v in t["loss_weights"].values()):
        raise ValueError("Loss weights must be finite and nonnegative")
    if any(t["loss_weights"][k] <= 0 for k in ("mean", "variance", "emotion", "auxiliary")):
        raise ValueError("All four primary supervision terms must remain enabled")


def save_resolved_config(config, path):
    portable_path(path).write_text(json.dumps(config, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")

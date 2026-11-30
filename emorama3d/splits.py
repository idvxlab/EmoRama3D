"""Deterministic scene-grouped outer folds and validation partitions."""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from .paths import portable_path
from typing import Any, Iterable


def _stable_rank(value: str, seed: int) -> str:
    return hashlib.sha256(f"{seed}:{value}".encode("utf-8")).hexdigest()


def grouped_kfold(records: Iterable[dict[str, Any]], num_folds: int) -> dict[str, int]:
    """Match GroupKFold's intent: assign largest groups to the lightest fold."""
    counts = Counter(record["scene_id"] for record in records)
    if len(counts) < num_folds:
        raise ValueError("Number of scene groups is smaller than num_folds")
    fold_sizes = [0] * num_folds
    assignment: dict[str, int] = {}
    for scene_id, size in sorted(counts.items(), key=lambda item: (-item[1], item[0])):
        fold = min(range(num_folds), key=lambda index: (fold_sizes[index], index))
        assignment[scene_id] = fold
        fold_sizes[fold] += size
    return assignment


def build_split_manifest(
    records: list[dict[str, Any]],
    num_folds: int = 5,
    validation_fraction: float = 0.125,
    seed: int = 20260916,
) -> dict[str, Any]:
    if not 0.0 < validation_fraction < 0.5:
        raise ValueError("validation_fraction must be between 0 and 0.5")
    outer = grouped_kfold(records, num_folds)
    all_scenes = sorted(outer)
    folds = []
    for fold in range(num_folds):
        test_scenes = {scene for scene, assigned in outer.items() if assigned == fold}
        candidates = [scene for scene in all_scenes if scene not in test_scenes]
        ranked = sorted(candidates, key=lambda scene: (_stable_rank(scene, seed + fold), scene))
        validation_count = max(1, round(len(candidates) * validation_fraction))
        validation_scenes = set(ranked[:validation_count])
        train_scenes = set(candidates) - validation_scenes
        fold_entry = {
            "fold": fold,
            "train_scene_ids": sorted(train_scenes),
            "validation_scene_ids": sorted(validation_scenes),
            "test_scene_ids": sorted(test_scenes),
        }
        for split_name in ("train", "validation", "test"):
            scenes = set(fold_entry[f"{split_name}_scene_ids"])
            fold_entry[f"{split_name}_sample_ids"] = sorted(
                record["sample_id"] for record in records if record["scene_id"] in scenes
            )
        folds.append(fold_entry)
    manifest = {
        "schema_version": 1,
        "strategy": "deterministic size-balanced GroupKFold with hash-ranked validation scenes",
        "group_key": "scene_id",
        "num_folds": num_folds,
        "validation_fraction": validation_fraction,
        "seed": seed,
        "num_scenes": len(all_scenes),
        "num_samples": len(records),
        "folds": folds,
    }
    validate_split_manifest(manifest, records)
    return manifest


def validate_split_manifest(manifest: dict[str, Any], records: list[dict[str, Any]]) -> None:
    if manifest.get("num_folds") != 5 or len(manifest["folds"]) != 5:
        raise ValueError("Exactly five folds required")
    if {f["fold"] for f in manifest["folds"]} != set(range(5)):
        raise ValueError("Invalid fold IDs")
    by_sample = {r["sample_id"]: r["scene_id"] for r in records}
    expected_samples = {record["sample_id"] for record in records}
    expected_scenes = {record["scene_id"] for record in records}
    test_sample_counts: Counter[str] = Counter()
    test_scene_counts: Counter[str] = Counter()
    for fold in manifest["folds"]:
        for part in ("train", "validation", "test"):
            ids = fold[f"{part}_sample_ids"]
            scenes = set(fold[f"{part}_scene_ids"])
            if not ids or len(ids) != len(set(ids)) or any(by_sample.get(s) not in scenes for s in ids):
                raise ValueError(f"Invalid sample-to-scene membership: {part}")
        scene_sets = [set(fold[f"{name}_scene_ids"]) for name in ("train", "validation", "test")]
        sample_sets = [set(fold[f"{name}_sample_ids"]) for name in ("train", "validation", "test")]
        if any(scene_sets[i] & scene_sets[j] for i in range(3) for j in range(i + 1, 3)):
            raise ValueError(f"Scene leakage in fold {fold['fold']}")
        if any(sample_sets[i] & sample_sets[j] for i in range(3) for j in range(i + 1, 3)):
            raise ValueError(f"Sample leakage in fold {fold['fold']}")
        if set.union(*scene_sets) != expected_scenes or set.union(*sample_sets) != expected_samples:
            raise ValueError(f"Incomplete partition in fold {fold['fold']}")
        test_sample_counts.update(sample_sets[2])
        test_scene_counts.update(scene_sets[2])
    if set(test_sample_counts) != expected_samples or set(test_sample_counts.values()) != {1}:
        raise ValueError("Every sample must appear in exactly one outer test fold")
    if set(test_scene_counts) != expected_scenes or set(test_scene_counts.values()) != {1}:
        raise ValueError("Every scene must appear in exactly one outer test fold")


def write_split_manifest(manifest: dict[str, Any], path: str | Path) -> None:
    target = portable_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def load_split_manifest(path: str | Path) -> dict[str, Any]:
    return json.loads(portable_path(path).read_text(encoding="utf-8"))


def records_for_fold(
    records: list[dict[str, Any]], manifest: dict[str, Any], fold: int
) -> dict[str, list[dict[str, Any]]]:
    entry = next((item for item in manifest["folds"] if item["fold"] == fold), None)
    if entry is None:
        raise ValueError(f"Fold {fold} is not present")
    by_id = {record["sample_id"]: record for record in records}
    return {
        name: [by_id[sample_id] for sample_id in entry[f"{name}_sample_ids"]]
        for name in ("train", "validation", "test")
    }


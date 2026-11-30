"""Raw counts are authoritative; probabilities are never normalized across labels."""
import json
import math
from dataclasses import dataclass
from pathlib import Path
from .paths import portable_path

from .constants import AUXILIARY_LABEL, CUBEMAP_FACES, EMOTION_LABELS, VAD_DIMENSIONS


def read_jsonl(path):
    with portable_path(path).open(encoding="utf-8-sig") as f:
        for line, text in enumerate(f, 1):
            if not text.strip():
                continue
            value = json.loads(text)
            if not isinstance(value, dict):
                raise ValueError(f"Expected object at {path}:{line}")
            yield line, value


def reject_smoothed_fields(value):
    if isinstance(value, dict):
        for key, child in value.items():
            if "smooth" in key.casefold():
                raise ValueError(f"Benchmark file contains forbidden field {key}")
            reject_smoothed_fields(child)
    elif isinstance(value, list):
        for child in value:
            reject_smoothed_fields(child)


def validate_distribution(r, expected_raters=13):
    reject_smoothed_fields(r)
    if not all(isinstance(r.get(k), str) and r[k] for k in ("sample_id", "scene_id", "render_id")):
        raise ValueError("Missing sample/scene/render ID")
    if r["sample_id"] != r["scene_id"] + r["render_id"] or r["num_raters"] != expected_raters:
        raise ValueError(f"Invalid ID or number of raters: {r['sample_id']}")
    for d in VAD_DIMENSIONS:
        v = r["vad"][d]
        counts = v["counts"]
        if len(counts) != 7 or any(type(x) is not int or x < 0 for x in counts) or sum(counts) != expected_raters or v["n"] != expected_raters:
            raise ValueError(f"Invalid raw counts: {r['sample_id']}/{d}")
        if len(v["pmf_raw"]) != 7 or any(not isinstance(p, (float, int)) or not math.isfinite(p) or abs(p-c/expected_raters) > 1e-6 for p,c in zip(v["pmf_raw"], counts)):
            raise ValueError("PMF differs from raw counts")
    for v in [r["emotion"][k] for k in EMOTION_LABELS] + [r["auxiliary_emotion"][AUXILIARY_LABEL]]:
        if v["n"] != expected_raters or type(v["count"]) is not int or not 0 <= v["count"] <= v["n"]:
            raise ValueError("Invalid prevalence counts")
        if not isinstance(v["prevalence_raw"], (float, int)) or not math.isfinite(v["prevalence_raw"]) or abs(v["prevalence_raw"]-v["count"]/v["n"]) > 1e-6:
            raise ValueError("Prevalence differs from raw counts")


def load_distributions(path):
    path = portable_path(path)
    if path.is_dir():
        rows = []
        for p in sorted(path.glob('*/*.json')):
            r = json.loads(p.read_text(encoding='utf-8-sig'))
            if (p.parent.name, p.stem) != (r['scene_id'], r['render_id']):
                raise ValueError(f'Annotation path/ID mismatch: {p}')
            rows.append(r)
    else:
        rows = [r for _,r in read_jsonl(path)]
    if not rows or len({r["sample_id"] for r in rows}) != len(rows):
        raise ValueError("Empty or duplicate samples")
    for r in rows:
        validate_distribution(r)
    return sorted(rows, key=lambda r:r["sample_id"])


def population_moments(pmf):
    mu = sum((k+1)*p for k,p in enumerate(pmf)) / sum(pmf)
    return mu, sum(p*(k+1-mu)**2 for k,p in enumerate(pmf)) / sum(pmf)


def extract_targets(r, kind="raw", include_pmf=False):
    if kind != "raw":
        raise ValueError("Only raw targets supported")
    pmfs = [[c/r["vad"][d]["n"] for c in r["vad"][d]["counts"]] for d in VAD_DIMENSIONS]
    moments = [population_moments(p) for p in pmfs]
    aux = r["auxiliary_emotion"][AUXILIARY_LABEL]
    result = {"vad_mean": [m[0] for m in moments], "vad_variance": [m[1] for m in moments],
              "emotion": [r["emotion"][k]["count"]/r["emotion"][k]["n"] for k in EMOTION_LABELS],
              "auxiliary": aux["count"]/aux["n"]}
    if include_pmf:
        result["pmf_raw"] = pmfs
    return result


def cache_paths(dataset_root, sample_id, input_kind):
    root = portable_path(dataset_root)
    if (root/'Panorama').is_dir():
        scene, render = sample_id.rsplit('r', 1)
        render = 'r'+render
        if input_kind == 'cubemap':
            return [root/'Cubemap'/scene/render/f'{face}.png' for face in CUBEMAP_FACES]
        if input_kind == 'equirectangular':
            return [root/'Panorama'/scene/f'{render}.png']
        raise ValueError(input_kind)
    base = portable_path(dataset_root)/"images"/sample_id
    if input_kind == "cubemap":
        return [base/f"{face}.png" for face in CUBEMAP_FACES]
    if input_kind == "equirectangular":
        return [base/"equirectangular.png"]
    raise ValueError(input_kind)


@dataclass(frozen=True)
class BenchmarkItem:
    record: dict
    targets: dict
    image_paths: tuple


class BenchmarkDataset:
    def __init__(self, records, dataset_root, input_kind="cubemap", augmentation="original", include_pmf=False, yaw_dir=None):
        self.records = list(records)
        self.dataset_root = portable_path(dataset_root)
        self.yaw_dir = yaw_dir
        self.input_kind = input_kind
        self.include_pmf = include_pmf
        self.views = {"original": (0,), "repeat10": (0,)*10, "yaw10": tuple(range(10))}[augmentation]
        if augmentation != "original" and input_kind != "equirectangular":
            raise ValueError("Yaw and repeat are ERP-only")

    def __len__(self):
        return len(self.records)*len(self.views)

    def __getitem__(self, index):
        r = self.records[index//len(self.views)]
        yaw = self.views[index%len(self.views)]
        if yaw:
            from .yaw_views import relative_path
            paths = [relative_path(self.dataset_root, r["sample_id"], yaw, self.yaw_dir)]
        else:
            paths = cache_paths(self.dataset_root, r["sample_id"], self.input_kind)
        if any(not p.is_file() for p in paths):
            raise FileNotFoundError(f"Missing prepared images: {paths}")
        return BenchmarkItem(r, extract_targets(r, include_pmf=self.include_pmf), tuple(paths))


def load_pil_images(paths):
    from PIL import Image
    result=[]
    for p in paths:
        with Image.open(p) as im:
            result.append(im.convert("RGB").copy())
    return result

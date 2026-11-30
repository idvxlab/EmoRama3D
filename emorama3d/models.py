"""Frozen/QLoRA backbones with moment and independent prevalence heads."""

from __future__ import annotations

import json
import re
from typing import Any, Sequence

import torch
from torch import nn

from .constants import EMOTION_LABELS, VAD_DIMENSIONS
from .data import BenchmarkItem, load_pil_images
from .metrics import validate_prediction


def require_transformers():
    try:
        import transformers
    except ImportError as exc:
        raise RuntimeError(
            "This model requires the benchmark training dependencies. Install them with "
            "`pip install -r requirements.txt`."
        ) from exc
    return transformers


class DistributionHead(nn.Module):
    """Attention-pool views/tokens into moments and 8+1 prevalence logits."""

    def __init__(self, input_dim: int, hidden_dim: int = 512, dropout: float = 0.2, distribution_aux: bool = False) -> None:
        super().__init__()
        self.attention = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.Tanh(), nn.Linear(hidden_dim, 1))
        self.shared = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.distribution_aux = distribution_aux
        self.mean_head = nn.Linear(hidden_dim, len(VAD_DIMENSIONS))
        self.variance_head = nn.Linear(hidden_dim, len(VAD_DIMENSIONS))
        # Allocate the optional head last so main-head initialization is identical across A/B/AB.

        self.emotion_head = nn.Linear(hidden_dim, len(EMOTION_LABELS))
        self.auxiliary_head = nn.Linear(hidden_dim, 1)
        if distribution_aux:
            with torch.random.fork_rng():
                self.vad_head = nn.Linear(hidden_dim, len(VAD_DIMENSIONS) * 7)

    def forward(self, features: torch.Tensor, mask: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        if features.ndim == 2:
            features = features.unsqueeze(1)
        scores = self.attention(features).squeeze(-1)
        if mask is not None:
            scores = scores.masked_fill(~mask.bool(), torch.finfo(scores.dtype).min)
        weights = torch.softmax(scores.float(), dim=-1).to(features.dtype)
        pooled = torch.sum(features * weights.unsqueeze(-1), dim=1)
        hidden = self.shared(pooled)
        result = {
            "vad_mean": 1 + 6 * torch.sigmoid(self.mean_head(hidden).float()),
            "emotion_logits": self.emotion_head(hidden),
            "auxiliary_logits": self.auxiliary_head(hidden).squeeze(-1),
        }
        result["vad_variance"] = 9 * torch.sigmoid(self.variance_head(hidden).float())
        if self.training and self.distribution_aux:
            result["vad_logits"] = self.vad_head(hidden).view(-1, len(VAD_DIMENSIONS), 7)
        return result


class SiglipDistributionModel(nn.Module):
    def __init__(self, model_id: str, hidden_dim: int = 512, dropout: float = 0.2, distribution_aux: bool = False) -> None:
        super().__init__()
        transformers = require_transformers()
        self.processor = transformers.AutoImageProcessor.from_pretrained(model_id)
        self.backbone = transformers.AutoModel.from_pretrained(model_id)
        for parameter in self.backbone.parameters():
            parameter.requires_grad = False
        vision_config = getattr(self.backbone.config, "vision_config", self.backbone.config)
        feature_dim = int(vision_config.hidden_size)
        self.head = DistributionHead(feature_dim, hidden_dim, dropout, distribution_aux)
        self.model_id = model_id

    def forward(self, items: Sequence[BenchmarkItem]) -> dict[str, torch.Tensor]:
        counts = [len(item.image_paths) for item in items]
        flat_images = [image for item in items for image in load_pil_images(item.image_paths)]
        device = next(self.head.parameters()).device
        inputs = self.processor(images=flat_images, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(device)
        with torch.no_grad():
            if hasattr(self.backbone, "vision_model"):
                outputs = self.backbone.vision_model(pixel_values=pixel_values, return_dict=True)
            else:
                outputs = self.backbone(pixel_values=pixel_values, return_dict=True)
            features = getattr(outputs, "pooler_output", None)
            if features is None:
                features = outputs.last_hidden_state.mean(dim=1)
        features = features.to(dtype=next(self.head.parameters()).dtype)
        max_views = max(counts)
        padded = features.new_zeros((len(items), max_views, features.shape[-1]))
        mask = torch.zeros((len(items), max_views), dtype=torch.bool, device=device)
        start = 0
        for row, count in enumerate(counts):
            padded[row, :count] = features[start : start + count]
            mask[row, :count] = True
            start += count
        token_count = int(outputs.last_hidden_state.shape[1]) if getattr(outputs, "last_hidden_state", None) is not None else None
        self.last_input_stats = {"num_images": len(flat_images), "batch_samples": len(items),
                                 "pixel_shape": list(pixel_values.shape), "source_image_sizes": [list(im.size) for im in flat_images],
                                 "visual_tokens": token_count * len(flat_images) if token_count is not None else None}
        return self.head(padded, mask)


def _multimodal_model_class(transformers):
    for name in ("AutoModelForImageTextToText", "AutoModelForVision2Seq", "AutoModelForMultimodalLM"):
        model_class = getattr(transformers, name, None)
        if model_class is not None:
            return model_class
    raise RuntimeError("Installed transformers does not expose a multimodal auto-model class")


def _qwen_messages(images: list[Any], prompt: str) -> list[dict[str, Any]]:
    return [
        {
            "role": "user",
            "content": [{"type": "image", "image": image} for image in images]
            + [{"type": "text", "text": prompt}],
        }
    ]


class QwenDistributionModel(nn.Module):
    """Qwen visual-language embeddings plus direct moment/prevalence heads."""

    FIXED_PROMPT = (
        "Inspect these ordered panoramic views (front, right, back, left, up, down). "
        "Encode the scene's spatial layout, lighting, materials, objects, and atmosphere."
    )

    def __init__(self, model_config: dict[str, Any], mode: str, hidden_dim: int = 512, distribution_aux: bool = False) -> None:
        super().__init__()
        if mode not in {"frozen", "qlora"}:
            raise ValueError("Qwen mode must be frozen or qlora")
        transformers = require_transformers()
        model_id = model_config["model_id"]
        self.processor = transformers.AutoProcessor.from_pretrained(model_id)
        load_kwargs: dict[str, Any] = {"torch_dtype": torch.bfloat16}
        if model_config.get("load_in_4bit", True):
            try:
                load_kwargs["quantization_config"] = transformers.BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.bfloat16,
                    bnb_4bit_use_double_quant=True,
                )
                load_kwargs["device_map"] = {"": 0}
            except AttributeError as exc:
                raise RuntimeError("The installed transformers lacks BitsAndBytesConfig") from exc
        model_class = _multimodal_model_class(transformers)
        self.backbone = model_class.from_pretrained(model_id, **load_kwargs)
        print("DEVICE MAP:", getattr(self.backbone, "hf_device_map", None))
        for parameter in self.backbone.parameters():
            parameter.requires_grad = False
        if mode == "qlora":
            self._add_lora(model_config)
        text_config = getattr(self.backbone.config, "text_config", self.backbone.config)
        self.head = DistributionHead(int(text_config.hidden_size), hidden_dim, 0.2, distribution_aux)
        backbone_device = next((p.device for p in self.backbone.parameters() if p.device.type != "meta"), torch.device("cpu"))
        self.head.to(backbone_device)
        self.model_id = model_id
        self.mode = mode

    def _add_lora(self, config: dict[str, Any]) -> None:
        try:
            from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
        except ImportError as exc:
            raise RuntimeError("QLoRA requires peft and bitsandbytes") from exc
        self.backbone = prepare_model_for_kbit_training(self.backbone, use_gradient_checkpointing=True)
        lora = LoraConfig(
            r=int(config["lora_rank"]),
            lora_alpha=int(config["lora_alpha"]),
            lora_dropout=float(config["lora_dropout"]),
            bias="none",
            task_type=TaskType.CAUSAL_LM,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        self.backbone = get_peft_model(self.backbone, lora)
        top_layers = int(config.get("top_language_layers", 0))
        layer_count = int(getattr(getattr(self.backbone.config, "text_config", None), "num_hidden_layers", 0))
        first_trainable = max(0, layer_count - top_layers) if top_layers and layer_count else 0
        for name, parameter in self.backbone.named_parameters():
            if "lora_" not in name:
                continue
            match = re.search(r"\.layers\.(\d+)\.", name)
            if match and int(match.group(1)) < first_trainable:
                parameter.requires_grad = False
            if any(token in name.casefold() for token in ("visual", "vision_tower")):
                parameter.requires_grad = False
    def _processor_inputs(self, items: Sequence[BenchmarkItem]) -> dict[str, torch.Tensor]:
        messages = [_qwen_messages(load_pil_images(item.image_paths),
                    self.FIXED_PROMPT if len(item.image_paths) == 6 else
                    "Inspect this single equirectangular panorama. Encode its spatial layout, lighting, materials, objects, and atmosphere.")
                    for item in items]
        texts = [self.processor.apply_chat_template(message, tokenize=False, add_generation_prompt=False) for message in messages]
        try:
            from qwen_vl_utils import process_vision_info
        except ImportError as exc:
            raise RuntimeError("Qwen image processing requires qwen-vl-utils") from exc
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self.processor(
            text=texts,
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )
        device = next(self.head.parameters()).device
        return {key: value.to(device) if hasattr(value, "to") else value for key, value in inputs.items()}

    def forward(self, items: Sequence[BenchmarkItem]) -> dict[str, torch.Tensor]:
        inputs = self._processor_inputs(items)
        self.last_input_stats = qwen_input_stats(inputs, self.backbone.config, len(items))
        outputs = self.backbone(**inputs, output_hidden_states=True, return_dict=True, use_cache=False)
        head_device = next(self.head.parameters()).device
        hidden = outputs.hidden_states[-1].to(
            device=head_device, dtype=next(self.head.parameters()).dtype
        )
        mask = None
        input_ids = inputs.get("input_ids")
        image_token_id = getattr(self.backbone.config, "image_token_id", None)
        if input_ids is not None and image_token_id is not None:
            candidate = input_ids.eq(int(image_token_id)).to(head_device)
            if candidate.shape[:2] == hidden.shape[:2] and bool(candidate.any(dim=1).all()):
                mask = candidate
        if mask is None:
            candidate = inputs.get("attention_mask")
            if candidate is not None:
                candidate = candidate.to(head_device)
                if candidate.shape[:2] == hidden.shape[:2]:
                    mask = candidate
        return self.head(hidden, mask)


class QwenZeroShotPredictor:
    """Strict JSON zero-shot predictor used only as a no-training reference."""

    PROMPT = """Inspect all six ordered panorama views of the same scene:
front, right, back, left, up, down.
Estimate the responses of 13 human observers immersed in this scene.
Valence: 1 unpleasant to 7 pleasant. Arousal: 1 calm to 7 activated.
Dominance: 1 little control to 7 strong control.
For each dimension estimate the population mean and population variance (ddof=0).
For each emotion estimate the fraction of observers who would select it. Multiple emotions
may be selected: these are nine independent marginal prevalences, NOT a categorical distribution.
No obvious feeling is selected alone; each emotion prevalence plus no_obvious_feeling must be <=1.
Return exactly one JSON object, no markdown, prose, missing keys, nulls, NaN or infinity:
{"vad_mean":{"valence":4.0,"arousal":4.0,"dominance":4.0},
 "vad_variance":{"valence":1.0,"arousal":1.0,"dominance":1.0},
 "emotion":{"amusement":0.0,"contentment":0.0,"awe":0.0,"excitement":0.0,
 "fear":0.0,"sadness":0.0,"disgust":0.0,"anger":0.0},"no_obvious_feeling":0.0}
The numbers above illustrate format only: replace them with estimates from the images.
Means must be in [1,7]; variances in [0,9]; all prevalences in [0,1].
Use decimal numeric values, not percentages or strings. Do not force prevalences to sum to one.
Inspect all six views and silently verify keys, finite numbers and ranges before responding.
"""

    def __init__(self, model_config: dict[str, Any]) -> None:
        transformers = require_transformers()
        self.processor = transformers.AutoProcessor.from_pretrained(model_config["model_id"])
        model_class = _multimodal_model_class(transformers)
        kwargs: dict[str, Any] = {"torch_dtype": torch.bfloat16, "device_map": {"": 0}}
        if model_config.get("load_in_4bit", True):
            kwargs["quantization_config"] = transformers.BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            )
        self.model = model_class.from_pretrained(model_config["model_id"], **kwargs)

    @staticmethod
    def parse_response(text: str) -> dict[str, Any]:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not match:
            raise ValueError("No JSON object in zero-shot response")
        value = json.loads(match.group(0))
        if set(value) != {"vad_mean", "vad_variance", "emotion", "no_obvious_feeling"}:
            raise ValueError("Unexpected or missing JSON keys")
        for key in ("vad_mean", "vad_variance"):
            if set(value[key]) != set(VAD_DIMENSIONS):
                raise ValueError(f"Invalid {key} dimensions")
        if set(value["emotion"]) != set(EMOTION_LABELS):
            raise ValueError("Invalid emotion labels")
        prediction = {
            "vad_mean": [value["vad_mean"][d] for d in VAD_DIMENSIONS],
            "vad_variance": [value["vad_variance"][d] for d in VAD_DIMENSIONS],
            "emotion": [value["emotion"][label] for label in EMOTION_LABELS],
            "auxiliary": value["no_obvious_feeling"],
        }
        validate_prediction(prediction)
        return prediction

    @torch.inference_mode()
    def predict(self, item: BenchmarkItem) -> tuple[dict[str, Any], str]:
        prompt = self.PROMPT if len(item.image_paths) == 6 else self.PROMPT.replace(
            "all six ordered panorama views of the same scene:\nfront, right, back, left, up, down.",
            "this single equirectangular panorama.").replace("all six views", "the panorama")
        messages = _qwen_messages(load_pil_images(item.image_paths), prompt)
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        from qwen_vl_utils import process_vision_info

        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self.processor(text=[text], images=image_inputs, videos=video_inputs, return_tensors="pt")
        device = next(self.model.parameters()).device
        inputs = {key: value.to(device) if hasattr(value, "to") else value for key, value in inputs.items()}
        self.last_input_stats = qwen_input_stats(inputs, self.model.config, 1)
        generated = self.model.generate(**inputs, max_new_tokens=700, do_sample=False, temperature=0.0)
        prompt_length = inputs["input_ids"].shape[1]
        raw = self.processor.batch_decode(generated[:, prompt_length:], skip_special_tokens=True)[0]
        # print("QWEN RAW OUTPUT:")
        # print(raw)
        self.last_raw_response = raw
        return self.parse_response(raw), raw


def qwen_input_stats(inputs, config, batch_samples):
    token_id = getattr(config, "image_token_id", None)
    ids = inputs.get("input_ids")
    grid = inputs.get("image_grid_thw")
    return {"batch_samples": batch_samples,
            "visual_tokens": int(ids.eq(token_id).sum()) if token_id is not None and ids is not None else None,
            "image_grid_thw": grid.detach().cpu().tolist() if grid is not None else None,
            "pixel_shape": list(inputs["pixel_values"].shape) if "pixel_values" in inputs else None}


def probabilities_from_logits(outputs):
    # The training-only PMF is deliberately absent from inference/prediction files.
    return {"vad_mean": outputs["vad_mean"], "vad_variance": outputs["vad_variance"],
            "emotion": outputs["emotion_logits"].float().sigmoid(),
            "auxiliary": outputs["auxiliary_logits"].float().sigmoid()}


def build_model(name, config):
    auxiliary = config["training"]["loss_weights"]["dist"] > 0
    if name == "siglip":
        v = config["models"]["siglip"]
        return SiglipDistributionModel(v["model_id"], v["hidden_dim"], v["dropout"], auxiliary)
    if name in {"qwen3_vl_frozen", "qwen3_vl"}:
        return QwenDistributionModel(config["models"]["qwen"],
                                     "frozen" if name.endswith("frozen") else "qlora",
                                     distribution_aux=auxiliary)
    raise ValueError(f"Unsupported model: {name}")

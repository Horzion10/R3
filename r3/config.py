"""Configuration definitions and prompt templates for R3."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

ENTITY_PARSE_PROMPT_TEMPLATE = (
    "Extract the key visual entities (concise attribute-noun phrases, 1 to {max_entities} items) "
    "needed to answer the question. Output ONLY a JSON list of strings.\n"
    "Question: {question}"
)

READ_JOINT_PROMPT_TEMPLATE = (
    "You are given the original image and a compact evidence view containing selected "
    "high-resolution local crops. Use both the global image and local evidence to answer "
    "the multiple-choice question.\n\n"
    "{question}\n"
    "Answer with the option letter only."
)

READ_SINGLE_PROMPT_TEMPLATE = (
    "{question}\n"
    "Answer with the option letter only."
)


@dataclass
class R3Config:
    backbone: str = "qwen25vl"  # "qwen25vl" or "internvl3"
    model_path: str = "Qwen/Qwen2.5-VL-7B-Instruct"
    dtype: str = "bfloat16"
    attn_implementation: str = "sdpa"
    device: str = "cuda:0"

    # Qwen2.5-VL pixel budget: [256, 8192] * 28^2
    min_pixels: int = 256 * 28 * 28
    max_pixels: int = 8192 * 28 * 28

    # InternVL3 dynamic tiling: 448x448 tiles, Table 1 max_num=128
    input_tile_size: int = 448
    max_num_tiles: int = 128

    # Stage 1: Entity extraction & Multi-View Visual Evidence Retrieval (Sec. 3.1-3.2)
    max_entities: int = 3
    select_layers_1based: list[int] = field(default_factory=lambda: [18, 19, 20])
    focus_prompt_template: str = "Please focus on {entity}."
    background_prior_prefix: str = "Please focus on"
    gaussian_sigma: float = 1.5
    proposal_threshold: float = 0.65
    top_k_per_view: int = 2
    shuffle_tile_size: int = 512
    shuffle_expand_factor: float = 1.2
    shuffle_seed: int = 2077
    fusion_nms_iou: float = 0.5
    max_candidates_per_entity: int = 4

    # Stage 2: Model-Native Evidence Reranking (Sec. 3.3)
    rerank_prompt_template: str = "Does this image contain {entity}? Answer Yes or No."

    # Stage 3: Retrieval-Augmented Visual Reading (Sec. 3.4)
    dedup_nms_iou: float = 0.5
    evidence_cell_size: int = 512
    decoding_mode: str = "greedy"  # "greedy" or "choice_logit"
    max_new_tokens: int = 16
    use_kv_prefix_cache: bool = True

    # Ablation switches (Table 2)
    enable_multiview: bool = True
    enable_reranking: bool = True


def load_config(path: str | Path | None = None, overrides: dict[str, Any] | None = None) -> R3Config:
    data: dict[str, Any] = {}
    if path is not None:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        if not isinstance(raw, dict):
            raise ValueError(f"Expected mapping in YAML config: {path}")
        data.update(raw)
    if overrides:
        for k, v in overrides.items():
            if v is not None:
                data[k] = v
    valid_fields = set(R3Config.__dataclass_fields__.keys())
    filtered = {k: v for k, v in data.items() if k in valid_fields}
    return R3Config(**filtered)

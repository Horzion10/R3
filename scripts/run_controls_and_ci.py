#!/usr/bin/env python3
"""Controlled V*Bench choice-logit sweep, budget-matched grid control, multi-seed SD,
hyperparameter sensitivity, paired 95% bootstrap CIs, and exact McNemar tests.

Reproduces Rebuttal [3] without accessing any ground-truth bounding boxes.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from r3 import R3Pipeline, load_config
from r3.parsing import extract_choices_from_question
from r3.proposals import (
    deduplicate_in_entity_order,
    make_uniform_grid_proposals,
    pack_evidence_canvas,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/qwen25vl_7b.yaml")
    p.add_argument("--dataset-json", required=True)
    p.add_argument("--image-root", default="")
    p.add_argument("--output-json", required=True)
    p.add_argument("--model-path", default=None)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seeds", default="42,123,2077")
    p.add_argument("--bootstrap-iters", type=int, default=10000)
    return p.parse_args()


def resolve_image_path(row: dict, image_root: str) -> Path:
    rel = row.get("image_path") or row.get("image")
    p = Path(rel)
    if not p.is_absolute() and image_root:
        p = Path(image_root) / p
    return p


def macro_accuracy(records: list[dict], key: str) -> float:
    by_cat: dict[str, list[int]] = defaultdict(list)
    for r in records:
        by_cat[str(r["category"])].append(int(r[key]))
    sub = [100.0 * sum(v) / len(v) for v in by_cat.values() if v]
    return float(sum(sub) / max(1, len(sub)))


def exact_mcnemar_p(vec_new: list[int], vec_ref: list[int]) -> tuple[int, int, float]:
    wins = sum(1 for a, b in zip(vec_new, vec_ref) if a == 1 and b == 0)
    losses = sum(1 for a, b in zip(vec_new, vec_ref) if a == 0 and b == 1)
    n = wins + losses
    if n == 0:
        return 0, 0, 1.0
    k = min(wins, losses)
    p_val = min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) * (0.5**n))
    return wins, losses, float(p_val)


def paired_bootstrap_ci(
    vec_new: list[int],
    vec_ref: list[int],
    n_iters: int = 10000,
    seed: int = 2027,
) -> dict:
    arr_new = np.asarray(vec_new, dtype=np.float64)
    arr_ref = np.asarray(vec_ref, dtype=np.float64)
    diff = (arr_new - arr_ref) * 100.0
    n = len(diff)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_iters, n))
    boot_means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    wins, losses, p_val = exact_mcnemar_p(vec_new, vec_ref)
    return {
        "n": n,
        "delta_pp": round(float(diff.mean()), 2),
        "ci95_pp": [round(float(lo), 2), round(float(hi), 2)],
        "wins": wins,
        "losses": losses,
        "mcnemar_p": p_val,
    }


def eval_uniform_grid_rerank(pipeline: R3Pipeline, orig_pref: dict, img: Image.Image, entities: list[str], q: str, choices: list[str]) -> str:
    w, h = img.size
    grid_cands = make_uniform_grid_proposals(w, h, tile_size=512)
    if not entities or not grid_cands:
        pred, _ = pipeline.engine.read_cached(orig_pref, None, q, choices, decoding_mode="choice_logit")
        return pred
    crop_items = [(img.crop(tuple(c["box"])), ent) for ent in entities for c in grid_cands]
    scores, _ = pipeline.engine.score_yesno_batched(crop_items)
    selected = []
    stride = len(grid_cands)
    for idx_e in range(len(entities)):
        sub = scores[idx_e * stride : (idx_e + 1) * stride]
        best_i = int(max(range(stride), key=lambda i: sub[i]))
        chosen = dict(grid_cands[best_i])
        chosen["score"] = float(sub[best_i])
        selected.append(chosen)
    dedup = deduplicate_in_entity_order(selected, iou_thr=0.5)
    ev = pack_evidence_canvas([img.crop(tuple(c["box"])) for c in dedup], cell_size=pipeline.cfg.evidence_cell_size)
    pred, _ = pipeline.engine.read_cached(orig_pref, ev, q, choices, decoding_mode="choice_logit")
    return pred


def main() -> None:
    args = parse_args()
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    cfg = load_config(
        args.config,
        overrides={
            "model_path": args.model_path,
            "device": args.device,
            "decoding_mode": "choice_logit",
        },
    )
    pipeline = R3Pipeline(cfg)
    items = json.loads(Path(args.dataset_json).read_text(encoding="utf-8"))

    records: list[dict] = []
    default_layers = list(cfg.select_layers_1based)

    for idx, row in enumerate(tqdm(items, desc="Running V*Bench controls & sensitivity")):
        img = Image.open(resolve_image_path(row, args.image_root)).convert("RGB")
        question = str(row.get("question") or row.get("Text") or "").strip()
        label = str(row.get("label") or row.get("labels") or row.get("Ground truth") or "").strip().upper()
        category = str(row.get("category") or "default")
        choices = extract_choices_from_question(question)
        entities = row.get("entities")
        if not isinstance(entities, list):
            entities, _ = pipeline.engine.parse_entities(question)
        entities = [str(e) for e in entities[: cfg.max_entities]]

        rec: dict = {"id": str(row.get("id", idx)), "category": category}

        # Shared full-layer original prefill for Base and Uniform-512+rerank control
        pipeline.engine.set_select_layers(default_layers)
        orig_pref = pipeline.engine.prefill_image_prefix(img, full_layers=True)
        pred_base, _ = pipeline.engine.read_cached(orig_pref, None, question, choices, decoding_mode="choice_logit")
        rec["base"] = int(pred_base == label)
        pred_uni = eval_uniform_grid_rerank(pipeline, orig_pref, img, entities, question, choices)
        rec["uniform512_rerank"] = int(pred_uni == label)
        del orig_pref

        # Multi-seed R3 runs
        for sd in seeds:
            pipeline.cfg.shuffle_seed = sd
            pipeline.cfg.proposal_threshold = 0.65
            pipeline.cfg.shuffle_expand_factor = 1.2
            pipeline.engine.set_select_layers(default_layers)
            out_sd = pipeline.answer(img, question, choices=choices, preparsed_entities=entities, decoding_mode="choice_logit")
            rec[f"r3_seed_{sd}"] = int(out_sd["prediction"] == label)

        # Hyperparameter sensitivity variants (evaluated at default seed)
        pipeline.cfg.shuffle_seed = seeds[-1]
        variants = [
            ("layer_15_17", [15, 16, 17], 0.65, 1.2),
            ("layer_21_23", [21, 22, 23], 0.65, 1.2),
            ("thr_055", default_layers, 0.55, 1.2),
            ("thr_075", default_layers, 0.75, 1.2),
            ("expand_10", default_layers, 0.65, 1.0),
        ]
        for v_name, v_layers, v_thr, v_exp in variants:
            pipeline.engine.set_select_layers(v_layers)
            pipeline.cfg.proposal_threshold = v_thr
            pipeline.cfg.shuffle_expand_factor = v_exp
            out_v = pipeline.answer(img, question, choices=choices, preparsed_entities=entities, decoding_mode="choice_logit")
            rec[v_name] = int(out_v["prediction"] == label)

        pipeline.engine.set_select_layers(default_layers)
        pipeline.cfg.proposal_threshold = 0.65
        pipeline.cfg.shuffle_expand_factor = 1.2
        records.append(rec)

    base_macro = macro_accuracy(records, "base")
    uni_macro = macro_accuracy(records, "uniform512_rerank")
    seed_macros = [macro_accuracy(records, f"r3_seed_{sd}") for sd in seeds]
    mean_3seed = float(np.mean(seed_macros))
    sd_3seed = float(np.std(seed_macros))

    variant_names = ["layer_15_17", "layer_21_23", "thr_055", "thr_075", "expand_10"]
    variant_macros = {vn: round(macro_accuracy(records, vn), 2) for vn in variant_names}

    paired_by_seed = {}
    base_vec = [r["base"] for r in records]
    uni_vec = [r["uniform512_rerank"] for r in records]
    for sd in seeds:
        s_vec = [r[f"r3_seed_{sd}"] for r in records]
        paired_by_seed[f"seed_{sd}_vs_base"] = paired_bootstrap_ci(s_vec, base_vec, n_iters=args.bootstrap_iters)
        paired_by_seed[f"seed_{sd}_vs_uniform512"] = paired_bootstrap_ci(s_vec, uni_vec, n_iters=args.bootstrap_iters)

    summary = {
        "n_samples": len(records),
        "three_seed_macro_sd_pp": round(sd_3seed, 2),
        "mean_gain_over_uniform512_macro_pp": round(mean_3seed - uni_macro, 2),
        "max_hyperparam_shift_from_3seed_mean_pp": round(
            max(abs(v - mean_3seed) for v in variant_macros.values()), 2
        ),
        "min_hyperparam_gain_over_base_macro_pp": round(
            min(v - base_macro for v in variant_macros.values()), 2
        ),
        "paired_tests_by_seed": paired_by_seed,
    }

    out_p = Path(args.output_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({"summary": summary, "records": records}, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

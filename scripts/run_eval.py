#!/usr/bin/env python3
"""Evaluate R3 (and Table 2 component ablations) on V*Bench, HR-Bench4K, and HR-Bench8K.

Note on GT isolation (Rebuttal [2]):
This script reads ONLY (id, image_path, question, label, category) for inference and
answer accuracy calculation. Ground-truth bounding boxes are NEVER read or passed to R3.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

from PIL import Image
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from r3 import R3Pipeline, load_config
from r3.parsing import extract_choices_from_question


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True, help="Path to YAML config (e.g., configs/qwen25vl_7b.yaml)")
    p.add_argument("--dataset-json", required=True, help="Benchmark JSON list of QA items")
    p.add_argument("--image-root", default="", help="Optional root directory prepended to relative image_path")
    p.add_argument("--output-json", required=True, help="Path to save predictions and summary")
    p.add_argument("--model-path", default=None, help="Optional override for HuggingFace/local model path")
    p.add_argument("--device", default="cuda:0")
    p.add_argument(
        "--mode",
        choices=["r3", "base", "wo_reranking", "wo_multiview"],
        default="r3",
        help="Evaluation variant (Table 1-2)",
    )
    p.add_argument("--shuffle-seed", type=int, default=None)
    p.add_argument("--max-num-tiles", type=int, default=None, help="Override max_num_tiles for InternVL3")
    return p.parse_args()


def resolve_image_path(row: dict, image_root: str) -> Path:
    rel = row.get("image_path") or row.get("image")
    if not rel:
        raise KeyError(f"Missing 'image_path' or 'image' in benchmark item: {row.get('id')}")
    p = Path(rel)
    if not p.is_absolute() and image_root:
        p = Path(image_root) / p
    return p


def compute_macro_summary(records: list[dict]) -> dict:
    by_cat: dict[str, list[int]] = defaultdict(list)
    for rec in records:
        cat = str(rec.get("category") or "overall")
        by_cat[cat].append(int(rec["correct"]))
    subset_acc = {
        cat: round(100.0 * sum(vals) / max(1, len(vals)), 2) for cat, vals in sorted(by_cat.items())
    }
    macro_avg = round(sum(subset_acc.values()) / max(1, len(subset_acc)), 2)
    micro_avg = round(100.0 * sum(int(r["correct"]) for r in records) / max(1, len(records)), 2)
    return {
        "num_samples": len(records),
        "subset_accuracy_pct": subset_acc,
        "macro_avg_pct": macro_avg,
        "micro_avg_pct": micro_avg,
    }


def main() -> None:
    args = parse_args()
    overrides = {
        "model_path": args.model_path,
        "device": args.device,
        "shuffle_seed": args.shuffle_seed,
        "max_num_tiles": args.max_num_tiles,
        "enable_reranking": args.mode != "wo_reranking",
        "enable_multiview": args.mode != "wo_multiview",
    }
    cfg = load_config(args.config, overrides=overrides)
    pipeline = R3Pipeline(cfg)

    items = json.loads(Path(args.dataset_json).read_text(encoding="utf-8"))
    records: list[dict] = []

    for idx, row in enumerate(tqdm(items, desc=f"Evaluating {args.mode} ({cfg.backbone})")):
        img_path = resolve_image_path(row, args.image_root)
        image = Image.open(img_path).convert("RGB")
        question = str(row.get("question") or row.get("Text") or "").strip()
        label = str(row.get("label") or row.get("labels") or row.get("Ground truth") or "").strip().upper()
        category = str(row.get("category") or "default")
        sample_id = str(row.get("id", idx))
        choices = extract_choices_from_question(question)

        if args.mode == "base":
            pred, b_meta = pipeline.engine.answer_baseline(image, question, choices)
            rec = {
                "id": sample_id,
                "category": category,
                "label": label,
                "prediction": pred,
                "raw_answer": b_meta.get("raw_answer", ""),
                "correct": pred == label,
                "stats": {"visual_tokens_total": b_meta.get("vis_tokens", 0), "calls": {"base": 1}},
            }
        else:
            out = pipeline.answer(image, question, choices=choices)
            rec = {
                "id": sample_id,
                "category": category,
                "label": label,
                "prediction": out["prediction"],
                "raw_answer": out["raw_answer"],
                "correct": out["prediction"] == label,
                "entities": out["entities"],
                "candidates_by_entity": out["candidates_by_entity"],
                "selected_regions": out["selected_regions"],
                "stats": out["stats"],
            }
        records.append(rec)

    summary = compute_macro_summary(records)
    payload = {
        "mode": args.mode,
        "backbone": cfg.backbone,
        "config": cfg.__dict__,
        "summary": summary,
        "records": records,
    }
    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

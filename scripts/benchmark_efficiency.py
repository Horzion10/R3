#!/usr/bin/env python3
"""Benchmark wall-clock latency, visual tokens, model calls, peak VRAM, and M-scaling.

Reproduces Rebuttal [1]:
  1 parse + 2 KV-cached image prefills (original/shuffled) + 2M short cached probes
  + 1 batched rerank (up to 4M small crops) + 1 cached Read.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from r3 import R3Pipeline, load_config
from r3.parsing import extract_choices_from_question


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/qwen25vl_7b.yaml")
    p.add_argument("--dataset-json", required=True)
    p.add_argument("--image-root", default="")
    p.add_argument("--output-json", required=True)
    p.add_argument("--model-path", default=None)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--samples-per-m", type=int, default=10, help="Stratified sample count per entity count M")
    return p.parse_args()


def resolve_image_path(row: dict, image_root: str) -> Path:
    rel = row.get("image_path") or row.get("image")
    p = Path(rel)
    if not p.is_absolute() and image_root:
        p = Path(image_root) / p
    return p


def sync_cuda(device: str) -> None:
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def peak_vram_gb(device: str) -> float:
    if device.startswith("cuda") and torch.cuda.is_available():
        return float(torch.cuda.max_memory_allocated() / 1e9)
    return 0.0


def reset_vram(device: str) -> None:
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config, overrides={"model_path": args.model_path, "device": args.device})
    pipeline = R3Pipeline(cfg)

    rows = json.loads(Path(args.dataset_json).read_text(encoding="utf-8"))
    dataset_m_counts: Counter[int] = Counter()
    stratified: dict[int, list[dict]] = defaultdict(list)
    seen_images: set[str] = set()

    for row in rows:
        ents = row.get("entities")
        if isinstance(ents, list) and ents:
            m_val = min(len(ents), cfg.max_entities)
            dataset_m_counts[m_val] += 1
            img_p = str(resolve_image_path(row, args.image_root))
            if len(stratified[m_val]) < args.samples_per_m and img_p not in seen_images and Path(img_p).exists():
                seen_images.add(img_p)
                stratified[m_val].append({**row, "_resolved_img": img_p, "_m": m_val})

    if not stratified:
        for row in rows[: args.samples_per_m]:
            img_p = str(resolve_image_path(row, args.image_root))
            if Path(img_p).exists():
                stratified[1].append({**row, "_resolved_img": img_p, "_m": 1})
        dataset_m_counts[1] = len(rows)

    selected = [item for m_key in sorted(stratified) for item in stratified[m_key]]

    # Warmup pass
    w_img = Image.open(selected[0]["_resolved_img"]).convert("RGB")
    w_q = str(selected[0].get("question") or selected[0].get("Text") or "")
    _ = pipeline.engine.answer_baseline(w_img, w_q, extract_choices_from_question(w_q))
    sync_cuda(cfg.device)

    records: list[dict] = []
    by_m: dict[int, list[dict]] = defaultdict(list)

    for rec in selected:
        img = Image.open(rec["_resolved_img"]).convert("RGB")
        question = str(rec.get("question") or rec.get("Text") or "").strip()
        choices = extract_choices_from_question(question)

        # 1. Base measurement
        reset_vram(cfg.device)
        sync_cuda(cfg.device)
        t0 = time.perf_counter()
        _, b_meta = pipeline.engine.answer_baseline(img, question, choices)
        sync_cuda(cfg.device)
        base_lat = time.perf_counter() - t0
        base_mem = peak_vram_gb(cfg.device)

        # 2. R3 measurement (including live entity parse call)
        reset_vram(cfg.device)
        sync_cuda(cfg.device)
        t0 = time.perf_counter()
        r3_out = pipeline.answer(img, question, choices=choices)
        sync_cuda(cfg.device)
        r3_lat = time.perf_counter() - t0
        r3_mem = peak_vram_gb(cfg.device)

        m_obs = max(1, int(r3_out["num_entities"]) or int(rec["_m"]))
        item_stat = {
            "id": str(rec.get("id", "")),
            "M": m_obs,
            "base_latency_s": round(base_lat, 4),
            "base_vis_tokens": b_meta.get("vis_tokens", 0),
            "base_peak_vram_gb": round(base_mem, 2),
            "r3_latency_s": round(r3_lat, 4),
            "r3_ratio_vs_base": round(r3_lat / max(1e-6, base_lat), 2),
            "r3_vis_tokens": r3_out["stats"]["visual_tokens_total"],
            "r3_peak_vram_gb": round(r3_mem, 2),
            "r3_calls": r3_out["stats"]["calls"],
        }
        records.append(item_stat)
        by_m[int(rec["_m"])].append(item_stat)

    per_m_summary = {}
    for m_key, group in sorted(by_m.items()):
        n = len(group)
        b_avg = sum(x["base_latency_s"] for x in group) / n
        r_avg = sum(x["r3_latency_s"] for x in group) / n
        per_m_summary[f"M={m_key}"] = {
            "n": n,
            "base_latency_s": round(b_avg, 2),
            "base_vis_tokens": round(sum(x["base_vis_tokens"] for x in group) / n),
            "base_peak_vram_gb": round(max(x["base_peak_vram_gb"] for x in group), 2),
            "r3_latency_s": round(r_avg, 2),
            "r3_ratio_vs_base": round(r_avg / max(1e-6, b_avg), 2),
            "r3_vis_tokens": round(sum(x["r3_vis_tokens"] for x in group) / n),
            "r3_peak_vram_gb": round(max(x["r3_peak_vram_gb"] for x in group), 2),
        }

    # Dataset-M-weighted summary across observed M buckets
    tot_weight = sum(dataset_m_counts[m] for m in by_m) or 1
    w_base = sum(
        (sum(x["base_latency_s"] for x in by_m[m]) / len(by_m[m])) * dataset_m_counts[m] for m in by_m
    ) / tot_weight
    w_r3 = sum(
        (sum(x["r3_latency_s"] for x in by_m[m]) / len(by_m[m])) * dataset_m_counts[m] for m in by_m
    ) / tot_weight
    w_tok = sum(
        (sum(x["r3_vis_tokens"] for x in by_m[m]) / len(by_m[m])) * dataset_m_counts[m] for m in by_m
    ) / tot_weight

    weighted_summary = {
        "dataset_m_distribution": dict(sorted(dataset_m_counts.items())),
        "weighted_base_latency_s": round(w_base, 2),
        "weighted_r3_latency_s": round(w_r3, 2),
        "weighted_ratio_vs_base": round(w_r3 / max(1e-6, w_base), 2),
        "weighted_r3_vis_tokens": round(w_tok),
        "max_base_peak_vram_gb": round(max(x["base_peak_vram_gb"] for x in records), 2),
        "max_r3_peak_vram_gb": round(max(x["r3_peak_vram_gb"] for x in records), 2),
    }

    out_payload = {
        "backbone": cfg.backbone,
        "dataset_m_weighted_summary": weighted_summary,
        "per_m_summary": per_m_summary,
        "records": records,
    }
    out_p = Path(args.output_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    print(json.dumps({"weighted": weighted_summary, "per_m": per_m_summary}, indent=2))


if __name__ == "__main__":
    main()

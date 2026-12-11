"""Unified R3 (Retrieve, Rerank, and Read) training-free inference pipeline.

Strictly operates on (Image, Question) inputs only -- ground-truth bounding boxes
are NEVER accepted or used anywhere during candidate generation, reranking, or reading.
"""

from __future__ import annotations

import time
from typing import Any

import torch
from PIL import Image

from .config import R3Config
from .parsing import extract_choices_from_question
from .proposals import (
    deduplicate_in_entity_order,
    extract_cc_proposals,
    make_shuffled_view,
    map_shuffled_proposals_to_original,
    nms_proposals,
    pack_evidence_canvas,
)


def build_engine(config: R3Config):
    backbone = config.backbone.lower()
    if backbone in {"qwen25vl", "qwen2.5-vl", "qwen"}:
        from .qwen25vl_engine import Qwen25VLR3Engine

        return Qwen25VLR3Engine(config)
    if backbone in {"internvl3", "internvl"}:
        from .internvl3_engine import InternVL3R3Engine

        return InternVL3R3Engine(config)
    raise ValueError(f"Unsupported backbone '{config.backbone}'. Expected 'qwen25vl' or 'internvl3'.")


class R3Pipeline:
    """End-to-end Retrieve-Rerank-Read pipeline matching Paper Sec. 3 & Author Response [1]-[3]."""

    def __init__(self, config: R3Config, engine: Any | None = None):
        self.cfg = config
        self.engine = engine if engine is not None else build_engine(config)

    @torch.inference_mode()
    def answer(
        self,
        image: Image.Image,
        question: str,
        choices: list[str] | None = None,
        preparsed_entities: list[str] | None = None,
        decoding_mode: str | None = None,
    ) -> dict[str, Any]:
        """Run R3 on a single (image, question) pair.

        Call breakdown for M entities:
          1 entity-parse call
          + 2 KV-cached image prefills (original full-layer + shuffled early-exit)
          + 2M short cached focus probes
          + 1 batched Yes/No rerank call (up to 4M small crops)
          + 1 cached Read call
        """
        t_start = time.perf_counter()
        valid_choices = choices or extract_choices_from_question(question)
        img_rgb = image.convert("RGB")
        img_w, img_h = img_rgb.size

        # 1. Entity parsing (Sec. 3.1: fallback to original image (I, Q) if empty)
        t0 = time.perf_counter()
        if preparsed_entities is not None:
            entities = list(preparsed_entities)[: self.cfg.max_entities]
            parse_calls = 0
            raw_ent_text = ""
        else:
            entities, p_meta = self.engine.parse_entities(question)
            parse_calls = p_meta["calls"]
            raw_ent_text = p_meta.get("raw_entity_output", "")
        t_parse = time.perf_counter() - t0

        # Prefill original image once (28 layers) -- shared across M retrieval probes AND final Read
        t0 = time.perf_counter()
        orig_pref = self.engine.prefill_image_prefix(img_rgb, full_layers=True)
        orig_vis_tokens = orig_pref["vis_tokens"]

        if not entities:
            pred, rd_meta = self.engine.read_cached(
                orig_pref, None, question, valid_choices, decoding_mode=decoding_mode
            )
            del orig_pref
            return {
                "prediction": pred,
                "raw_answer": rd_meta.get("raw_answer", ""),
                "entities": [],
                "num_entities": 0,
                "candidates_by_entity": {},
                "selected_regions": [],
                "stats": {
                    "latency_total_s": time.perf_counter() - t_start,
                    "latency_parse_s": t_parse,
                    "visual_tokens_total": orig_vis_tokens,
                    "calls": {
                        "parse": parse_calls,
                        "image_prefills": 1,
                        "cached_probes": 0,
                        "batched_rerank": 0,
                        "cached_read": 1,
                    },
                },
            }

        orig_heatmaps: dict[str, Any] = {}
        probe_calls = 0
        for ent in entities:
            hm_o, m_o = self.engine.extract_entity_heatmap_cached(orig_pref, ent)
            orig_heatmaps[ent] = hm_o
            probe_calls += m_o["calls"]
        t_orig = time.perf_counter() - t0

        # 2. Shuffled-view prefill (early-exit at max selected layer) + M short cached probes
        t0 = time.perf_counter()
        shuf_vis_tokens = 0
        prefill_calls = 1
        shuf_heatmaps: dict[str, Any] = {}
        tile_meta: list[dict] = []
        shuf_size = (img_w, img_h)

        if self.cfg.enable_multiview:
            shuf_img, tile_meta = make_shuffled_view(
                img_rgb,
                tile_size=self.cfg.shuffle_tile_size,
                expand_factor=self.cfg.shuffle_expand_factor,
                seed=self.cfg.shuffle_seed,
            )
            shuf_size = shuf_img.size
            shuf_pref = self.engine.prefill_image_prefix(shuf_img, full_layers=False)
            shuf_vis_tokens = shuf_pref["vis_tokens"]
            prefill_calls += 1
            for ent in entities:
                hm_s, m_s = self.engine.extract_entity_heatmap_cached(shuf_pref, ent)
                shuf_heatmaps[ent] = hm_s
                probe_calls += m_s["calls"]
            del shuf_pref
        t_shuf = time.perf_counter() - t0

        # Fuse top-2 8-connected components per view via NMS_0.5 (Sec. 3.2 Eq. 2)
        all_crop_items: list[tuple[Image.Image, str]] = []
        entity_slices: list[tuple[str, list[dict], list[dict], list[dict], int, int]] = []
        for ent in entities:
            o_raw = extract_cc_proposals(
                orig_heatmaps[ent],
                img_w,
                img_h,
                threshold=self.cfg.proposal_threshold,
                top_k=self.cfg.top_k_per_view,
            )
            o_props = [
                {
                    "raw_box": c["raw_box"],
                    "box": c["box"],
                    "score": float(c["score"]),
                    "view": "original",
                }
                for c in o_raw
            ]
            s_props: list[dict] = []
            if self.cfg.enable_multiview and ent in shuf_heatmaps:
                s_raw = extract_cc_proposals(
                    shuf_heatmaps[ent],
                    shuf_size[0],
                    shuf_size[1],
                    threshold=self.cfg.proposal_threshold,
                    top_k=self.cfg.top_k_per_view,
                )
                s_props = map_shuffled_proposals_to_original(
                    s_raw,
                    tile_meta,
                    img_w,
                    img_h,
                    tile_size=self.cfg.shuffle_tile_size,
                )
            fused = nms_proposals(
                o_props + s_props,
                iou_thr=self.cfg.fusion_nms_iou,
                max_keep=self.cfg.max_candidates_per_entity,
            )
            st_idx = len(all_crop_items)
            for cand in fused:
                all_crop_items.append((img_rgb.crop(tuple(cand["box"])), ent))
            entity_slices.append((ent, o_props, s_props, fused, st_idx, len(all_crop_items)))

        # 3. Single batched Yes/No entity-presence reranking across up to 4M candidate crops (Sec. 3.3 Eq. 3)
        t0 = time.perf_counter()
        rerank_vis_tokens = 0
        rerank_calls = 0
        if self.cfg.enable_reranking and all_crop_items:
            all_scores, rr_meta = self.engine.score_yesno_batched(all_crop_items)
            rerank_vis_tokens = rr_meta["vis_tokens"]
            rerank_calls = rr_meta["calls"]
        else:
            all_scores = [0.0] * len(all_crop_items)
        t_rerank = time.perf_counter() - t0

        candidates_by_entity: dict[str, dict[str, Any]] = {}
        selected_per_entity: list[dict[str, Any]] = []
        for ent_idx, (ent, o_props, s_props, fused, st_idx, ed_idx) in enumerate(entity_slices):
            sub_scores = all_scores[st_idx:ed_idx]
            scored_cands = []
            for idx, cand in enumerate(fused):
                item = dict(cand)
                item["attn_score"] = float(cand["score"])
                item["presence_score"] = (
                    float(sub_scores[idx]) if self.cfg.enable_reranking else float(cand["score"])
                )
                scored_cands.append(item)

            chosen = None
            if scored_cands:
                if self.cfg.enable_reranking:
                    best_i = max(range(len(scored_cands)), key=lambda i: scored_cands[i]["presence_score"])
                else:
                    best_i = max(range(len(scored_cands)), key=lambda i: scored_cands[i]["attn_score"])
                chosen = dict(scored_cands[best_i])
                chosen["entity"] = ent
                chosen["entity_order"] = ent_idx
                chosen["score"] = chosen["presence_score"]
                selected_per_entity.append(chosen)

            candidates_by_entity[ent] = {
                "original_top2": o_props,
                "shuffled_top2": s_props,
                "fused_candidates": scored_cands,
                "selected_top1": chosen,
            }

        # 4. Cross-entity deduplication at IoU 0.5 preserving entity-extraction order (Sec. 3.4)
        # If no valid candidate is obtained across entities, ev_image is None -> fallback to (I, Q) (Sec. 3.1)
        t0 = time.perf_counter()
        dedup_selected = deduplicate_in_entity_order(selected_per_entity, iou_thr=self.cfg.dedup_nms_iou)
        ev_image = (
            pack_evidence_canvas(
                [img_rgb.crop(tuple(c["box"])) for c in dedup_selected],
                cell_size=self.cfg.evidence_cell_size,
            )
            if dedup_selected
            else None
        )
        pred, rd_meta = self.engine.read_cached(
            orig_pref, ev_image, question, valid_choices, decoding_mode=decoding_mode
        )
        read_vis_tokens = rd_meta["vis_tokens"]
        del orig_pref
        t_read = time.perf_counter() - t0

        return {
            "prediction": pred,
            "raw_answer": rd_meta.get("raw_answer", ""),
            "choice_scores": rd_meta.get("choice_scores", {}),
            "entities": entities,
            "raw_entity_output": raw_ent_text,
            "num_entities": len(entities),
            "candidates_by_entity": candidates_by_entity,
            "selected_regions": dedup_selected,
            "stats": {
                "latency_total_s": time.perf_counter() - t_start,
                "latency_parse_s": t_parse,
                "latency_orig_prefill_probe_s": t_orig,
                "latency_shuf_prefill_probe_s": t_shuf,
                "latency_rerank_s": t_rerank,
                "latency_read_s": t_read,
                "visual_tokens_total": orig_vis_tokens + shuf_vis_tokens + rerank_vis_tokens + read_vis_tokens,
                "visual_tokens_breakdown": {
                    "orig_prefill": orig_vis_tokens,
                    "shuf_prefill": shuf_vis_tokens,
                    "rerank_crops": rerank_vis_tokens,
                    "evidence_read": read_vis_tokens,
                },
                "calls": {
                    "parse": parse_calls,
                    "image_prefills": prefill_calls,
                    "cached_probes": probe_calls,
                    "batched_rerank": rerank_calls,
                    "cached_read": rd_meta["calls"],
                },
            },
        }

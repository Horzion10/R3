#!/usr/bin/env python3
"""Offline localization evaluation for Paper Tables 3 and 4 on V*Bench.

IMPORTANT (Rebuttal [2]):
Official V*Bench ground-truth bounding boxes are read EXCLUSIVELY by this standalone
post-hoc evaluation script to compute IoU >= 0.5 proposal recall (Table 3) and top-1
selection accuracy (Table 4). They are NEVER used during inference, proposal generation,
or reranking.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from r3.proposals import bbox_iou


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--predictions-json", required=True, help="Saved output JSON from scripts/run_eval.py")
    p.add_argument("--vstar-gt-json", required=True, help="Official V*Bench annotation JSON containing GT boxes")
    p.add_argument("--iou-threshold", type=float, default=0.5)
    return p.parse_args()


def normalize_gt_boxes(raw_boxes: list) -> list[list[float]]:
    """Convert [x, y, w, h] or [x1, y1, x2, y2] official V*Bench annotations to [x1, y1, x2, y2]."""
    out: list[list[float]] = []
    if not raw_boxes:
        return out
    if isinstance(raw_boxes[0], (int, float)):
        raw_boxes = [raw_boxes]
    for b in raw_boxes:
        if len(b) != 4:
            continue
        x, y, v3, v4 = [float(v) for v in b]
        # Official V*Bench annotations store [x, y, width, height]
        out.append([x, y, x + v3, y + v4])
    return out


def best_iou(cands: list[dict], gt_boxes: list[list[float]]) -> float:
    if not cands or not gt_boxes:
        return 0.0
    return max(bbox_iou(c["box"], gt) for c in cands for gt in gt_boxes)


def main() -> None:
    args = parse_args()
    pred_data = json.loads(Path(args.predictions_json).read_text(encoding="utf-8"))
    gt_items = json.loads(Path(args.vstar_gt_json).read_text(encoding="utf-8"))
    gt_by_id = {
        str(item.get("id", idx)): normalize_gt_boxes(item.get("bounding_box") or item.get("gt_boxes") or [])
        for idx, item in enumerate(gt_items)
    }

    thr = args.iou_threshold
    n_pairs = 0
    o_hits = s_hits = f_hits = o_only = s_only = 0
    o_miou = s_miou = f_miou = 0.0
    attn1_hits = rerank1_hits = rescue = regression = 0

    for rec in pred_data.get("records", []):
        gt_boxes = gt_by_id.get(str(rec.get("id")), [])
        if not gt_boxes:
            continue
        cands_by_ent = rec.get("candidates_by_entity") or {}
        for _ent, pack in cands_by_ent.items():
            n_pairs += 1
            o_cands = pack.get("original_top2") or []
            s_cands = pack.get("shuffled_top2") or []
            f_cands = pack.get("fused_candidates") or []

            io_o = best_iou(o_cands, gt_boxes)
            io_s = best_iou(s_cands, gt_boxes)
            io_f = best_iou(f_cands, gt_boxes)
            o_miou += io_o
            s_miou += io_s
            f_miou += io_f

            hit_o = io_o >= thr
            hit_s = io_s >= thr
            hit_f = io_f >= thr
            o_hits += int(hit_o)
            s_hits += int(hit_s)
            f_hits += int(hit_f)
            o_only += int(hit_o and not hit_s)
            s_only += int(hit_s and not hit_o)

            # Table 4: Attention@1 vs. Rerank@1 on identical fused candidates
            if f_cands:
                top_attn = max(f_cands, key=lambda c: float(c.get("attn_score", c.get("score", 0.0))))
                top_rerank = max(f_cands, key=lambda c: float(c.get("presence_score", 0.0)))
                ok_attn = best_iou([top_attn], gt_boxes) >= thr
                ok_rerank = best_iou([top_rerank], gt_boxes) >= thr
            else:
                ok_attn = False
                ok_rerank = False

            attn1_hits += int(ok_attn)
            rerank1_hits += int(ok_rerank)
            rescue += int((not ok_attn) and ok_rerank)
            regression += int(ok_attn and (not ok_rerank))

    denom = max(1, n_pairs)
    report = {
        "num_question_entity_pairs": n_pairs,
        "iou_threshold": thr,
        "table3_proposal_localization": {
            "O@2_recall_pct": round(100.0 * o_hits / denom, 1),
            "S@2_recall_pct": round(100.0 * s_hits / denom, 1),
            "F@<=4_recall_pct": round(100.0 * f_hits / denom, 1),
            "O_only_pct": round(100.0 * o_only / denom, 1),
            "S_only_pct": round(100.0 * s_only / denom, 1),
            "O@2_oracle_mIoU_pct": round(100.0 * o_miou / denom, 1),
            "S@2_oracle_mIoU_pct": round(100.0 * s_miou / denom, 1),
            "F@<=4_oracle_mIoU_pct": round(100.0 * f_miou / denom, 1),
        },
        "table4_top1_crop_selection": {
            "Attn@1_pct": round(100.0 * attn1_hits / denom, 1),
            "Rerank@1_pct": round(100.0 * rerank1_hits / denom, 1),
            "Delta_pp": round(100.0 * (rerank1_hits - attn1_hits) / denom, 1),
            "Rescue_pct": round(100.0 * rescue / denom, 1),
            "Regression_pct": round(100.0 * regression / denom, 1),
        },
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

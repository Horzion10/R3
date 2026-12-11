"""Multi-view region proposal generation, NMS fusion, and compact evidence packing.

Implements Paper Section 3.2 and 3.4 verbatim without ANY ground-truth box inputs.
"""

from __future__ import annotations

import math
import random

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from skimage.measure import label, regionprops


def normalize_map(arr: np.ndarray) -> np.ndarray:
    """Min-max normalize a 2D response map to [0, 1]."""
    out = np.asarray(arr, dtype=np.float32)
    mn = float(out.min())
    out = out - mn
    mx = float(out.max())
    if mx > 1e-8:
        out = out / mx
    return out


def refine_relevance_map(
    raw_entity_map: np.ndarray,
    raw_bg_map: np.ndarray,
    sigma: float = 1.5,
) -> np.ndarray:
    """Paper Sec. 3.2:
    Smooth attention map with Gaussian (sigma=1.5), normalize response to [0, 1],
    subtract normalized background prior induced by generic search tokens ('Please focus on'),
    clip negative residuals to zero, and renormalize to [0, 1].
    """
    ent = np.asarray(raw_entity_map, dtype=np.float32)
    bg = np.asarray(raw_bg_map, dtype=np.float32)
    if sigma > 0:
        ent = gaussian_filter(ent, sigma=sigma)
        bg = gaussian_filter(bg, sigma=sigma)
    ent_norm = normalize_map(ent)
    bg_norm = normalize_map(bg)
    residual = np.maximum(ent_norm - bg_norm, 0.0)
    return normalize_map(residual)


def bbox_iou(box_a: list[float] | list[int], box_b: list[float] | list[int]) -> float:
    x1 = max(float(box_a[0]), float(box_b[0]))
    y1 = max(float(box_a[1]), float(box_b[1]))
    x2 = min(float(box_a[2]), float(box_b[2]))
    y2 = min(float(box_a[3]), float(box_b[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, float(box_a[2]) - float(box_a[0])) * max(0.0, float(box_a[3]) - float(box_a[1]))
    area_b = max(0.0, float(box_b[2]) - float(box_b[0])) * max(0.0, float(box_b[3]) - float(box_b[1]))
    union = area_a + area_b - inter
    return float(inter / union) if union > 1e-8 else 0.0


def clamp_int_box(box: list[float], img_w: int, img_h: int) -> list[int]:
    """Scale/clamp normalized-grid box to valid integer pixel coordinates in [0, img_w] x [0, img_h]."""
    x1 = max(0, min(img_w - 1, int(round(box[0]))))
    y1 = max(0, min(img_h - 1, int(round(box[1]))))
    x2 = max(x1 + 1, min(img_w, int(round(box[2]))))
    y2 = max(y1 + 1, min(img_h, int(round(box[3]))))
    return [x1, y1, x2, y2]


def extract_cc_proposals(
    heatmap: np.ndarray,
    img_w: int,
    img_h: int,
    threshold: float = 0.65,
    top_k: int = 2,
) -> list[dict]:
    """Paper Sec. 3.2: apply fixed threshold (0.65) to retain high-response regions.
    Eight-connected components are ranked by their summed relevance, and the two
    highest-scoring components are converted to boxes. Heatmap coordinates are normalized
    by visual-grid dimensions and scaled to the corresponding source-image window.
    If no region exceeds threshold, returns an empty list (Sec. 3.1 & Tables 3-4).
    """
    hh, hw = heatmap.shape
    mask = heatmap >= threshold
    if not np.any(mask):
        return []
    labeled = label(mask, connectivity=2)  # connectivity=2 in 2D is 8-connected
    props = regionprops(labeled, intensity_image=heatmap)
    candidates: list[dict] = []
    for pr in props:
        min_r, min_c, max_r, max_c = pr.bbox
        sum_rel = float(np.sum(heatmap[labeled == pr.label]))
        x1 = (min_c / hw) * img_w
        y1 = (min_r / hh) * img_h
        x2 = (max_c / hw) * img_w
        y2 = (max_r / hh) * img_h
        raw_box = [x1, y1, x2, y2]
        candidates.append(
            {
                "raw_box": raw_box,
                "box": clamp_int_box(raw_box, img_w, img_h),
                "score": sum_rel,
                "peak": float(pr.intensity_max),
                "area_cells": int(pr.area),
            }
        )
    candidates.sort(key=lambda item: item["score"], reverse=True)
    return candidates[:top_k]


def make_shuffled_view(
    image: Image.Image,
    tile_size: int = 512,
    expand_factor: float = 1.2,
    seed: int = 2077,
) -> tuple[Image.Image, list[dict]]:
    """Paper Sec. 3.2: divide image I into 512x512 core tiles, expand each window about
    its center by a factor of 1.2 (shifted inward at image boundaries), resize to common
    512x512 tile size, and place into a randomly shuffled grid using a fixed random seed.
    """
    w, h = image.size
    cols = max(1, math.ceil(w / tile_size))
    rows = max(1, math.ceil(h / tile_size))
    tiles: list[dict] = []
    for r in range(rows):
        for c in range(cols):
            x1 = c * tile_size
            y1 = r * tile_size
            x2 = min(w, (c + 1) * tile_size)
            y2 = min(h, (r + 1) * tile_size)
            cx = 0.5 * (x1 + x2)
            cy = 0.5 * (y1 + y2)
            ew = min(float(w), (x2 - x1) * expand_factor)
            eh = min(float(h), (y2 - y1) * expand_factor)
            sx1 = max(0.0, min(cx - 0.5 * ew, float(w) - ew))
            sy1 = max(0.0, min(cy - 0.5 * eh, float(h) - eh))
            sx2 = min(float(w), sx1 + ew)
            sy2 = min(float(h), sy1 + eh)
            crop = image.crop((int(round(sx1)), int(round(sy1)), int(round(sx2)), int(round(sy2))))
            resized = crop.resize((tile_size, tile_size), Image.BICUBIC)
            tiles.append({"src_box": [sx1, sy1, sx2, sy2], "img": resized})

    perm = list(range(len(tiles)))
    random.Random(seed).shuffle(perm)
    canvas = Image.new("RGB", (cols * tile_size, rows * tile_size), (0, 0, 0))
    tile_meta: list[dict] = []
    for slot_idx, src_idx in enumerate(perm):
        dr, dc = divmod(slot_idx, cols)
        dx1, dy1 = dc * tile_size, dr * tile_size
        canvas.paste(tiles[src_idx]["img"], (dx1, dy1))
        tile_meta.append(
            {
                "dst_box": [dx1, dy1, dx1 + tile_size, dy1 + tile_size],
                "src_box": tiles[src_idx]["src_box"],
            }
        )
    return canvas, tile_meta


def map_shuffled_proposals_to_original(
    shuf_cands: list[dict],
    tile_meta: list[dict],
    img_w: int,
    img_h: int,
    tile_size: int = 512,
) -> list[dict]:
    """Paper Sec. 3.2 Eq. (2): split components crossing a stitched tile boundary into
    tile-local boxes before inverse mapping T_s^{-1} back to original-image coordinates.
    """
    mapped: list[dict] = []
    for cand in shuf_cands:
        bx1, by1, bx2, by2 = cand["raw_box"]
        b_area = max(1e-6, (bx2 - bx1) * (by2 - by1))
        for tm in tile_meta:
            dx1, dy1, dx2, dy2 = tm["dst_box"]
            ix1 = max(bx1, dx1)
            iy1 = max(by1, dy1)
            ix2 = min(bx2, dx2)
            iy2 = min(by2, dy2)
            if ix2 <= ix1 + 1.0 or iy2 <= iy1 + 1.0:
                continue
            frac = ((ix2 - ix1) * (iy2 - iy1)) / b_area
            sx1, sy1, sx2, sy2 = tm["src_box"]
            sw, sh = sx2 - sx1, sy2 - sy1
            ox1 = sx1 + ((ix1 - dx1) / tile_size) * sw
            oy1 = sy1 + ((iy1 - dy1) / tile_size) * sh
            ox2 = sx1 + ((ix2 - dx1) / tile_size) * sw
            oy2 = sy1 + ((iy2 - dy1) / tile_size) * sh
            raw_box = [ox1, oy1, ox2, oy2]
            mapped.append(
                {
                    "raw_box": raw_box,
                    "box": clamp_int_box(raw_box, img_w, img_h),
                    "score": cand["score"] * frac,
                    "view": "shuffled",
                }
            )
    mapped.sort(key=lambda item: item["score"], reverse=True)
    return mapped[: max(2, len(shuf_cands))]


def nms_proposals(
    proposals: list[dict],
    iou_thr: float = 0.5,
    max_keep: int | None = None,
) -> list[dict]:
    """Paper Sec. 3.2 Eq. (2): overlap suppression at IoU 0.5 retaining larger score."""
    ordered = sorted(proposals, key=lambda item: item["score"], reverse=True)
    kept: list[dict] = []
    for cand in ordered:
        if all(bbox_iou(cand["box"], prev["box"]) <= iou_thr for prev in kept):
            kept.append(cand)
            if max_keep is not None and len(kept) >= max_keep:
                break
    return kept


def deduplicate_in_entity_order(
    selected_per_entity: list[dict],
    iou_thr: float = 0.5,
) -> list[dict]:
    """Paper Sec. 3.4: remove duplicate selections across entities at an IoU of 0.5
    and arrange the remaining crops in entity-extraction order.
    """
    kept: list[dict] = []
    for cand in selected_per_entity:
        if all(bbox_iou(cand["box"], prev["box"]) <= iou_thr for prev in kept):
            kept.append(cand)
    return kept


def make_uniform_grid_proposals(
    img_w: int,
    img_h: int,
    tile_size: int = 512,
) -> list[dict]:
    """Budget-matched uniform 512x512 grid baseline (4 quadrant-centered 512x512 crops,
    matching R3's <=4 candidate reranking budget per entity without attention).
    """
    bw = min(img_w, tile_size)
    bh = min(img_h, tile_size)
    boxes: list[dict] = []
    for r in range(2):
        for c in range(2):
            cx = (c + 0.5) * (img_w / 2.0)
            cy = (r + 0.5) * (img_h / 2.0)
            x1 = max(0.0, min(cx - 0.5 * bw, float(img_w - bw)))
            y1 = max(0.0, min(cy - 0.5 * bh, float(img_h - bh)))
            raw = [x1, y1, x1 + bw, y1 + bh]
            boxes.append(
                {
                    "raw_box": raw,
                    "box": clamp_int_box(raw, img_w, img_h),
                    "score": 1.0,
                    "view": "uniform_512x512",
                }
            )
    return boxes


def pack_evidence_canvas(crops: list[Image.Image], cell_size: int = 512) -> Image.Image:
    """Paper Sec. 3.4: arrange remaining crops in entity-extraction order on a compact,
    near-square canvas. Each crop preserves its aspect ratio and is padded within a common cell.
    """
    n = len(crops)
    if n == 0:
        raise ValueError("Cannot pack an empty list of crops.")
    if n == 1:
        return crops[0]
    cols = math.ceil(math.sqrt(n))
    rows = math.ceil(n / cols)
    canvas = Image.new("RGB", (cols * cell_size, rows * cell_size), (0, 0, 0))
    for idx, crop in enumerate(crops):
        cw, ch = crop.size
        scale = min(cell_size / max(1, cw), cell_size / max(1, ch))
        nw = max(1, int(round(cw * scale)))
        nh = max(1, int(round(ch * scale)))
        resized = crop.resize((nw, nh), Image.BICUBIC)
        r, c = divmod(idx, cols)
        ox = c * cell_size + (cell_size - nw) // 2
        oy = r * cell_size + (cell_size - nh) // 2
        canvas.paste(resized, (ox, oy))
    return canvas

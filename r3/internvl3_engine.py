"""InternVL3-8B R3 inference engine with self-contained 448x448 dynamic tiling and KV-prefix reuse."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image
from torchvision.transforms.functional import InterpolationMode
from transformers import AutoModel, AutoTokenizer
from transformers.cache_utils import DynamicCache
from transformers.models.qwen2.modeling_qwen2 import (
    apply_rotary_pos_emb,
    create_causal_mask,
    create_sliding_window_causal_mask,
    repeat_kv,
)

from .config import (
    ENTITY_PARSE_PROMPT_TEMPLATE,
    READ_JOINT_PROMPT_TEMPLATE,
    READ_SINGLE_PROMPT_TEMPLATE,
    R3Config,
)
from .parsing import (
    clean_question_stem,
    locate_entity_and_bg_token_spans,
    parse_entity_json_response,
    parse_option_letter,
)
from .proposals import refine_relevance_map

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_internvl_transform(input_size: int = 448) -> T.Compose:
    return T.Compose(
        [
            T.Lambda(lambda img: img.convert("RGB") if img.mode != "RGB" else img),
            T.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),
            T.ToTensor(),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def _find_closest_aspect_ratio(
    aspect_ratio: float,
    target_ratios: list[tuple[int, int]],
    width: int,
    height: int,
    image_size: int,
) -> tuple[int, int]:
    best_ratio_diff = float("inf")
    best_ratio = (1, 1)
    area = width * height
    for ratio in target_ratios:
        target_ar = ratio[0] / ratio[1]
        ratio_diff = abs(aspect_ratio - target_ar)
        if ratio_diff < best_ratio_diff:
            best_ratio_diff = ratio_diff
            best_ratio = ratio
        elif ratio_diff == best_ratio_diff:
            if area > 0.5 * image_size * image_size * ratio[0] * ratio[1]:
                best_ratio = ratio
    return best_ratio


def dynamic_preprocess_with_grid(
    image: Image.Image,
    min_num: int = 1,
    max_num: int = 128,
    image_size: int = 448,
    use_thumbnail: bool = True,
) -> tuple[list[Image.Image], list[tuple[int, int]]]:
    """Self-contained InternVL3 dynamic tiling returning 448x448 tiles and (gx, gy) indices."""
    orig_w, orig_h = image.size
    aspect_ratio = orig_w / max(1, orig_h)
    target_ratios = sorted(
        {
            (i, j)
            for n in range(min_num, max_num + 1)
            for i in range(1, n + 1)
            for j in range(1, n + 1)
            if min_num <= i * j <= max_num
        },
        key=lambda r: r[0] * r[1],
    )
    target_ar = _find_closest_aspect_ratio(aspect_ratio, target_ratios, orig_w, orig_h, image_size)
    target_w = image_size * target_ar[0]
    target_h = image_size * target_ar[1]
    cols = target_w // image_size
    blocks = target_ar[0] * target_ar[1]

    resized_img = image.resize((target_w, target_h))
    tiles: list[Image.Image] = []
    block_indices: list[tuple[int, int]] = []
    for i in range(blocks):
        gx, gy = i % cols, i // cols
        box = (gx * image_size, gy * image_size, (gx + 1) * image_size, (gy + 1) * image_size)
        tiles.append(resized_img.crop(box))
        block_indices.append((gx, gy))
    if use_thumbnail and len(tiles) != 1:
        tiles.append(image.resize((image_size, image_size)))
        block_indices.append((-1, -1))
    return tiles, block_indices


class InternVL3R3Engine:
    """R3 engine for InternVL3-8B (448x448 dynamic tiling, L15/28, KV-prefix reuse)."""

    def __init__(self, config: R3Config):
        self.cfg = config
        self.device = config.device
        torch_dtype = torch.bfloat16 if config.dtype == "bfloat16" else torch.float16
        self.select_layers_0based = [l - 1 for l in config.select_layers_1based]
        self._max_exit_layer = max(self.select_layers_0based) + 1
        self.tile_size = config.input_tile_size
        self.max_num = config.max_num_tiles
        self._transform = build_internvl_transform(self.tile_size)

        self.model = AutoModel.from_pretrained(
            config.model_path,
            torch_dtype=torch_dtype,
            low_cpu_mem_usage=True,
            trust_remote_code=True,
            device_map=config.device,
        ).eval()
        self.tokenizer = AutoTokenizer.from_pretrained(
            config.model_path, trust_remote_code=True, use_fast=True
        )
        if hasattr(self.model.language_model, "set_attn_implementation"):
            self.model.language_model.set_attn_implementation(config.attn_implementation)

        self._lm_model = self.model.language_model.model
        self._lm_head = self.model.language_model.lm_head
        self._embed = self._lm_model.embed_tokens
        self.num_image_token = int(getattr(self.model, "num_image_token", 256))
        self.grid_side = int(round(math.sqrt(self.num_image_token)))
        self.system_message = getattr(
            self.model,
            "system_message",
            "你是书生·万象，英文名是InternVL，是由上海人工智能实验室、清华大学及多家合作单位联合开发的多模态大语言模型。",
        )

        self.img_start_id = self.tokenizer.convert_tokens_to_ids("<img>")
        self.img_end_id = self.tokenizer.convert_tokens_to_ids("</img>")
        self.img_ctx_id = self.tokenizer.convert_tokens_to_ids("<IMG_CONTEXT>")
        self.model.img_context_token_id = self.img_ctx_id
        self.im_end_id = self.tokenizer.convert_tokens_to_ids("<|im_end|>")

        self.yes_ids = self._first_token_ids(["Yes", " Yes", "yes", " yes"])
        self.no_ids = self._first_token_ids(["No", " No", "no", " no"])
        self.choice_ids = {
            ch: self._first_token_ids([ch, f" {ch}"]) for ch in ("A", "B", "C", "D")
        }
        self._stop_ids = {
            tid
            for tid in (self.im_end_id, self.tokenizer.eos_token_id)
            if isinstance(tid, int) and tid >= 0
        }

    def _first_token_ids(self, variants: list[str]) -> list[int]:
        ids: list[int] = []
        for text in variants:
            toks = self.tokenizer.encode(text, add_special_tokens=False)
            if toks and toks[0] not in ids:
                ids.append(toks[0])
        return ids

    def set_select_layers(self, layers_1based: list[int]) -> None:
        self.select_layers_0based = [l - 1 for l in layers_1based]
        self._max_exit_layer = max(self.select_layers_0based) + 1

    def _load_tiles(self, image: Image.Image) -> tuple[torch.Tensor, list[tuple[int, int]]]:
        tiles, block_indices = dynamic_preprocess_with_grid(
            image,
            max_num=self.max_num,
            image_size=self.tile_size,
            use_thumbnail=True,
        )
        pv = torch.stack([self._transform(t) for t in tiles])
        dtype = torch.bfloat16 if self.cfg.dtype == "bfloat16" else torch.float16
        return pv.to(dtype=dtype, device=self.device), block_indices

    def _build_chatml_ids(self, user_content: str, num_patches_list: list[int] | None = None) -> torch.Tensor:
        query = user_content
        if num_patches_list:
            for n_patches in num_patches_list:
                img_tok_str = "<img>" + ("<IMG_CONTEXT>" * (self.num_image_token * n_patches)) + "</img>"
                query = query.replace("<image>", img_tok_str, 1)
        full_prompt = (
            f"<|im_start|>system\n{self.system_message}<|im_end|>\n"
            f"<|im_start|>user\n{query}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
        return self.tokenizer(full_prompt, return_tensors="pt")["input_ids"].to(self.device)

    @torch.inference_mode()
    def _run_qwen2_layers(
        self,
        inputs_embeds: torch.Tensor,
        past_key_values: DynamicCache,
        num_layers: int,
        capture_target_rel_indices: torch.Tensor | None = None,
        return_logits: bool = False,
    ) -> tuple[torch.Tensor | None, dict[int, np.ndarray]]:
        hidden_states = inputs_embeds
        past_seen = past_key_values.get_seq_length()
        q_len = hidden_states.shape[1]
        cache_position = torch.arange(past_seen, past_seen + q_len, device=hidden_states.device)
        position_ids = cache_position.unsqueeze(0)
        full_mask = torch.ones(
            (hidden_states.shape[0], past_seen + q_len),
            device=hidden_states.device,
            dtype=torch.long,
        )
        mask_kwargs = {
            "config": self._lm_model.config,
            "input_embeds": hidden_states,
            "attention_mask": full_mask,
            "cache_position": cache_position,
            "past_key_values": past_key_values,
            "position_ids": position_ids,
        }
        causal_mask_mapping = {"full_attention": create_causal_mask(**mask_kwargs)}
        if getattr(self._lm_model, "has_sliding_layers", False):
            causal_mask_mapping["sliding_attention"] = create_sliding_window_causal_mask(**mask_kwargs)
        position_embeddings = self._lm_model.rotary_emb(hidden_states, position_ids)

        captured: dict[int, np.ndarray] = {}
        for layer_idx in range(num_layers):
            layer = self._lm_model.layers[layer_idx]
            if capture_target_rel_indices is not None and layer_idx in self.select_layers_0based:
                normed = layer.input_layernorm(hidden_states)
                attn = layer.self_attn
                bsz = normed.shape[0]
                q = attn.q_proj(normed).view(bsz, q_len, -1, attn.head_dim).transpose(1, 2)
                k = attn.k_proj(normed).view(bsz, q_len, -1, attn.head_dim).transpose(1, 2)
                cos, sin = position_embeddings
                q, k = apply_rotary_pos_emb(q, k, cos, sin)
                if past_seen > 0:
                    prev_k = (
                        past_key_values.layers[layer_idx].keys
                        if hasattr(past_key_values, "layers")
                        else past_key_values.key_cache[layer_idx]
                    )
                    k_full = torch.cat([prev_k, k], dim=2)
                else:
                    k_full = k
                q_sel = q.index_select(dim=2, index=capture_target_rel_indices)
                k_rep = repeat_kv(k_full, attn.num_key_value_groups)
                scores = torch.matmul(q_sel, k_rep.transpose(2, 3)) * (1.0 / math.sqrt(attn.head_dim))
                total_len = k_full.shape[2]
                pos_k = torch.arange(total_len, device=scores.device)[None, :]
                abs_t = (past_seen + capture_target_rel_indices)[:, None]
                scores = scores.masked_fill((pos_k > abs_t)[None, None, :, :], torch.finfo(scores.dtype).min)
                probs = F.softmax(scores.float(), dim=-1)
                # Average across all N_h=28 heads -> [T_target, K_total]
                captured[layer_idx] = probs[0].mean(dim=0).cpu().numpy()

            layer_out = layer(
                hidden_states,
                attention_mask=causal_mask_mapping[layer.attention_type],
                position_ids=position_ids,
                past_key_values=past_key_values,
                output_attentions=False,
                use_cache=True,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
            )
            hidden_states = layer_out[0] if isinstance(layer_out, tuple) else layer_out

        logits = None
        if return_logits:
            hidden_states = self._lm_model.norm(hidden_states)
            logits = self._lm_head(hidden_states[:, -1:, :])[0, 0].float()
        return logits, captured

    @torch.inference_mode()
    def parse_entities(self, question: str) -> tuple[list[str], dict[str, Any]]:
        """1 text-only call to parse 1..3 concise attribute-noun phrases as JSON."""
        q_stem = clean_question_stem(question)
        prompt = ENTITY_PARSE_PROMPT_TEMPLATE.format(
            max_entities=self.cfg.max_entities,
            question=q_stem,
        )
        input_ids = self._build_chatml_ids(prompt, num_patches_list=None)
        attn_mask = torch.ones_like(input_ids)
        out = self.model.language_model.generate(
            input_ids=input_ids,
            attention_mask=attn_mask,
            max_new_tokens=48,
            do_sample=False,
            eos_token_id=self.im_end_id,
        )
        raw = self.tokenizer.decode(out[0, input_ids.shape[1] :], skip_special_tokens=True).strip()
        entities = parse_entity_json_response(raw, max_entities=self.cfg.max_entities)
        return entities, {"calls": 1, "raw_entity_output": raw}

    @torch.inference_mode()
    def prefill_image_prefix(self, image: Image.Image, full_layers: bool = True) -> dict[str, Any]:
        """Encode 448x448 dynamic tiles once into a reusable DynamicCache."""
        num_layers = len(self._lm_model.layers) if full_layers else self._max_exit_layer
        pixel_values, block_indices = self._load_tiles(image)
        n_patches = int(pixel_values.shape[0])
        full_ids = self._build_chatml_ids("<image>\nPLACEHOLDER", num_patches_list=[n_patches])
        ids_list = full_ids[0].tolist()
        all_img_start = ids_list.index(self.img_start_id) + 1
        all_img_end = ids_list.index(self.img_end_id)
        # Include trailing '\n' right after </img> so suffix begins cleanly at 'Please focus on...'
        prefix_len = all_img_end + 2
        prefix_ids = full_ids[:, :prefix_len]

        vit_embeds = self.model.extract_feature(pixel_values)
        embeds = self._embed(prefix_ids)
        bsz, seq_len, dim = embeds.shape
        flat_e = embeds.reshape(bsz * seq_len, dim)
        flat_id = prefix_ids.reshape(bsz * seq_len)
        flat_e[flat_id == self.img_ctx_id] = vit_embeds.reshape(-1, dim).to(embeds.device, embeds.dtype)
        embeds = flat_e.reshape(bsz, seq_len, dim)

        cache = DynamicCache()
        self._run_qwen2_layers(embeds, cache, num_layers=num_layers, return_logits=False)

        step = self.num_image_token
        img_start = list(range(all_img_start, all_img_end - step + 1, step))
        img_end = list(range(all_img_start + step, all_img_end + 1, step))
        valid_tiles = [(x, y) for (x, y) in block_indices if x >= 0 and y >= 0]
        grid_w = max(x for x, _ in valid_tiles) + 1 if valid_tiles else 1
        grid_h = max(y for _, y in valid_tiles) + 1 if valid_tiles else 1

        return {
            "cache": cache,
            "prefix_len": prefix_len,
            "prefix_ids": prefix_ids,
            "n_patches": n_patches,
            "vis_tokens": int((prefix_ids == self.img_ctx_id).sum().item()),
            "img_start": img_start,
            "img_end": img_end,
            "block_indices": block_indices,
            "grid_hw": (grid_h, grid_w),
            "num_layers": num_layers,
        }

    def _stitch_tile_attention(self, prefix_state: dict[str, Any], att_1d: np.ndarray) -> np.ndarray:
        grid_h, grid_w = prefix_state["grid_hw"]
        s = self.grid_side
        canvas = np.zeros((grid_h * s, grid_w * s), dtype=np.float32)
        for tile_idx, (bx, by) in enumerate(prefix_state["block_indices"]):
            if bx < 0 or by < 0:
                continue
            st = prefix_state["img_start"][tile_idx]
            ed = prefix_state["img_end"][tile_idx]
            if ed <= len(att_1d):
                canvas[by * s : (by + 1) * s, bx * s : (bx + 1) * s] = att_1d[st:ed].reshape(s, s)
        return canvas

    @torch.inference_mode()
    def extract_entity_heatmap_cached(
        self,
        prefix_state: dict[str, Any],
        entity: str,
        sigma: float | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Short cached focus probe matching exact entity subword span after 'Please focus on'."""
        cache: DynamicCache = prefix_state["cache"]
        plen: int = prefix_state["prefix_len"]
        cache.crop(plen)

        prompt = self.cfg.focus_prompt_template.format(entity=entity)
        full_ids = self._build_chatml_ids("<image>\n" + prompt, num_patches_list=[prefix_state["n_patches"]])
        suf_ids = full_ids[:, plen:]

        bg_rel, ent_rel = locate_entity_and_bg_token_spans(
            self.tokenizer,
            suf_ids[0].tolist(),
            bg_prefix=self.cfg.background_prior_prefix,
            stop_token_ids=self._stop_ids,
        )
        all_rel = torch.tensor(bg_rel + ent_rel, device=self.device, dtype=torch.long)

        suf_embeds = self._embed(suf_ids)
        _, captured = self._run_qwen2_layers(
            suf_embeds,
            cache,
            num_layers=self._max_exit_layer,
            capture_target_rel_indices=all_rel,
            return_logits=False,
        )
        cache.crop(plen)

        n_bg = len(bg_rel)
        layer_ent, layer_bg = [], []
        for li in self.select_layers_0based:
            mat = captured[li]  # [T_target, K_total]
            layer_bg.append(self._stitch_tile_attention(prefix_state, mat[:n_bg].mean(axis=0)))
            layer_ent.append(self._stitch_tile_attention(prefix_state, mat[n_bg:].mean(axis=0)))
        raw_ent = np.mean(layer_ent, axis=0)
        raw_bg = np.mean(layer_bg, axis=0)
        sig = self.cfg.gaussian_sigma if sigma is None else sigma
        refined = refine_relevance_map(raw_ent, raw_bg, sigma=sig)
        return refined, {"calls": 1, "probe_tokens": int(suf_ids.shape[1]), "vis_tokens": 0}

    @torch.inference_mode()
    def score_yesno_batched(
        self,
        items: list[tuple[Image.Image, str]],
    ) -> tuple[list[float], dict[str, Any]]:
        """Single batched Yes/No presence scoring across up to 4M candidate crops."""
        if not items:
            return [], {"calls": 0, "vis_tokens": 0}
        pv_list, ids_list = [], []
        tot_vis = 0
        for crop, entity in items:
            prompt = self.cfg.rerank_prompt_template.format(entity=entity)
            pv, _ = self._load_tiles(crop)
            n_p = int(pv.shape[0])
            ids = self._build_chatml_ids("<image>\n" + prompt, num_patches_list=[n_p])
            pv_list.append(pv)
            ids_list.append(ids[0])
            tot_vis += int((ids == self.img_ctx_id).sum().item())

        all_pv = torch.cat(pv_list, dim=0)
        vit_embeds = self.model.extract_feature(all_pv)
        max_len = max(seq.shape[0] for seq in ids_list)
        pad_id = (
            self.tokenizer.pad_token_id
            if self.tokenizer.pad_token_id is not None
            else self.tokenizer.eos_token_id
        )
        bsz = len(items)
        padded_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=self.device)
        attn_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=self.device)
        for i, seq in enumerate(ids_list):
            seq_len = seq.shape[0]
            padded_ids[i, max_len - seq_len :] = seq
            attn_mask[i, max_len - seq_len :] = 1

        embeds = self._embed(padded_ids)
        flat_e = embeds.reshape(bsz * max_len, -1)
        flat_id = padded_ids.reshape(bsz * max_len)
        flat_e[flat_id == self.img_ctx_id] = vit_embeds.reshape(-1, embeds.shape[-1]).to(
            embeds.device, embeds.dtype
        )
        embeds = flat_e.reshape(bsz, max_len, -1)

        out = self.model.language_model(
            inputs_embeds=embeds,
            attention_mask=attn_mask,
            use_cache=False,
            output_attentions=False,
            return_dict=True,
        )
        logits = out.logits[:, -1, :].float()
        y_lp = torch.logsumexp(logits[:, self.yes_ids], dim=-1)
        n_lp = torch.logsumexp(logits[:, self.no_ids], dim=-1)
        # Paper Sec. 3.3 Eq. (3): exp(l_Yes) / (exp(l_Yes) + exp(l_No))
        two_way = torch.softmax(torch.stack([y_lp, n_lp], dim=-1), dim=-1)
        probs = two_way[:, 0].tolist()
        return [float(x) for x in probs], {"calls": 1, "vis_tokens": tot_vis}

    def _score_choice_logits(self, logits: torch.Tensor, choices: list[str]) -> dict[str, float]:
        return {
            ch: float(torch.logsumexp(logits[self.choice_ids[ch]], dim=0).item())
            for ch in choices
            if ch in self.choice_ids
        }

    @torch.inference_mode()
    def read_cached(
        self,
        prefix_state: dict[str, Any],
        ev_image: Image.Image | None,
        question: str,
        choices: list[str],
        decoding_mode: str | None = None,
    ) -> tuple[str, dict[str, Any]]:
        """Final Read reusing cached 28-layer KV states of original image I."""
        mode = decoding_mode or self.cfg.decoding_mode
        cache: DynamicCache = prefix_state["cache"]
        plen: int = prefix_state["prefix_len"]
        cache.crop(plen)

        prompt = (
            READ_JOINT_PROMPT_TEMPLATE.format(question=question.strip())
            if ev_image is not None
            else READ_SINGLE_PROMPT_TEMPLATE.format(question=question.strip())
        )

        if ev_image is not None:
            ev_pv, _ = self._load_tiles(ev_image)
            n_ev = int(ev_pv.shape[0])
            full_ids = self._build_chatml_ids(
                "<image>\n<image>\n" + prompt,
                num_patches_list=[prefix_state["n_patches"], n_ev],
            )
            suf_ids = full_ids[:, plen:]
            ev_vit = self.model.extract_feature(ev_pv)
            suf_embeds = self._embed(suf_ids)
            bsz, seq_len, dim = suf_embeds.shape
            flat_e = suf_embeds.reshape(bsz * seq_len, dim)
            flat_id = suf_ids.reshape(bsz * seq_len)
            flat_e[flat_id == self.img_ctx_id] = ev_vit.reshape(-1, dim).to(
                suf_embeds.device, suf_embeds.dtype
            )
            suf_embeds = flat_e.reshape(bsz, seq_len, dim)
            ev_vis_tokens = int((suf_ids == self.img_ctx_id).sum().item())
        else:
            full_ids = self._build_chatml_ids(
                "<image>\n" + prompt,
                num_patches_list=[prefix_state["n_patches"]],
            )
            suf_ids = full_ids[:, plen:]
            suf_embeds = self._embed(suf_ids)
            ev_vis_tokens = 0

        first_logits, _ = self._run_qwen2_layers(
            suf_embeds, cache, num_layers=len(self._lm_model.layers), return_logits=True
        )
        choice_scores = self._score_choice_logits(first_logits, choices)

        if mode == "choice_logit":
            cache.crop(plen)
            pred = max(choice_scores, key=choice_scores.get)
            return pred, {
                "calls": 1,
                "vis_tokens": ev_vis_tokens,
                "raw_answer": pred,
                "choice_scores": choice_scores,
                "decoding_mode": "choice_logit",
            }

        gen_token_ids: list[int] = []
        next_tok = int(torch.argmax(first_logits).item())
        max_steps = max(1, self.cfg.max_new_tokens)

        for _ in range(max_steps):
            if next_tok in self._stop_ids:
                break
            gen_token_ids.append(next_tok)
            if len(gen_token_ids) >= max_steps:
                break
            tok_tensor = torch.tensor([[next_tok]], device=self.device, dtype=torch.long)
            tok_embeds = self._embed(tok_tensor)
            step_logits, _ = self._run_qwen2_layers(
                tok_embeds, cache, num_layers=len(self._lm_model.layers), return_logits=True
            )
            next_tok = int(torch.argmax(step_logits).item())

        cache.crop(plen)
        raw_text = self.tokenizer.decode(gen_token_ids, skip_special_tokens=True).strip()
        pred = parse_option_letter(raw_text, choices)
        return pred, {
            "calls": 1,
            "vis_tokens": ev_vis_tokens,
            "raw_answer": raw_text,
            "choice_scores": choice_scores,
            "decoding_mode": "greedy",
        }

    @torch.inference_mode()
    def answer_baseline(
        self,
        image: Image.Image,
        question: str,
        choices: list[str],
        decoding_mode: str | None = None,
    ) -> tuple[str, dict[str, Any]]:
        """Direct unmodified base-model evaluation for baseline comparisons."""
        pref = self.prefill_image_prefix(image, full_layers=True)
        vis_toks = pref["vis_tokens"]
        pred, meta = self.read_cached(pref, None, question, choices, decoding_mode=decoding_mode)
        del pref
        meta["vis_tokens"] = vis_toks
        return pred, meta

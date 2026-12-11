"""Qwen2.5-VL-7B-Instruct R3 inference engine with KV-prefix reuse and batched reranking."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from transformers.cache_utils import DynamicCache
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
    apply_multimodal_rotary_pos_emb,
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

IMAGE_PAD_TOKEN_ID = 151655
VISION_START_TOKEN_ID = 151652
VISION_END_TOKEN_ID = 151653
IM_END_TOKEN_ID = 151645


def _crop_cache(cache: DynamicCache, length: int) -> None:
    cache.crop(length)


class Qwen25VLR3Engine:
    """R3 engine for Qwen2.5-VL-7B-Instruct (BF16 + SDPA + KV-cached visual prefixes)."""

    def __init__(self, config: R3Config):
        self.cfg = config
        self.device = config.device
        torch_dtype = torch.bfloat16 if config.dtype == "bfloat16" else torch.float16
        self.select_layers_0based = [l - 1 for l in config.select_layers_1based]
        self._max_exit_layer = max(self.select_layers_0based) + 1

        self.processor = AutoProcessor.from_pretrained(
            config.model_path,
            min_pixels=config.min_pixels,
            max_pixels=config.max_pixels,
        )
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            config.model_path,
            dtype=torch_dtype,
            attn_implementation=config.attn_implementation,
            device_map=config.device,
        ).eval()

        self.tokenizer = self.processor.tokenizer
        self._lm = self.model.model.language_model
        self._visual = self.model.model.visual
        self._embed = self._lm.embed_tokens

        self.yes_ids = self._single_token_ids(["Yes", " Yes", "yes", " yes"])
        self.no_ids = self._single_token_ids(["No", " No", "no", " no"])
        self.choice_ids = {
            ch: self._single_token_ids([ch, f" {ch}"]) for ch in ("A", "B", "C", "D")
        }
        self._stop_ids = {
            tid
            for tid in (
                IM_END_TOKEN_ID,
                self.tokenizer.eos_token_id,
                self.tokenizer.convert_tokens_to_ids("<|endoftext|>"),
            )
            if isinstance(tid, int) and tid >= 0
        }

        dummy_msg = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": Image.new("RGB", (64, 64))},
                    {"type": "text", "text": "PLACEHOLDER"},
                ],
            }
        ]
        tmpl = self.processor.apply_chat_template(dummy_msg, tokenize=False, add_generation_prompt=True)
        vis_end = "<|vision_end|>"
        split_idx = tmpl.index(vis_end) + len(vis_end)
        self._prefix_str = tmpl[:split_idx]
        self._suffix_template = tmpl[split_idx:]

    def _single_token_ids(self, variants: list[str]) -> list[int]:
        ids: list[int] = []
        for text in variants:
            toks = self.tokenizer.encode(text, add_special_tokens=False)
            if len(toks) == 1 and toks[0] not in ids:
                ids.append(toks[0])
        return ids

    def set_select_layers(self, layers_1based: list[int]) -> None:
        self.select_layers_0based = [l - 1 for l in layers_1based]
        self._max_exit_layer = max(self.select_layers_0based) + 1

    @torch.inference_mode()
    def _build_image_embeds(self, inputs: dict[str, Any]) -> torch.Tensor:
        input_ids = inputs["input_ids"]
        embeds = self._embed(input_ids)
        if inputs.get("pixel_values") is not None:
            pv = inputs["pixel_values"].type(self._visual.dtype)
            grid = inputs["image_grid_thw"]
            img_embeds = self._visual(pv, grid_thw=grid)
            if isinstance(img_embeds, tuple):
                img_embeds = img_embeds[0]
            mask = (input_ids == IMAGE_PAD_TOKEN_ID).unsqueeze(-1).expand_as(embeds)
            embeds = embeds.masked_scatter(mask, img_embeds.to(embeds.device, embeds.dtype))
        return embeds

    @torch.inference_mode()
    def _run_lm_layers(
        self,
        inputs_embeds: torch.Tensor,
        position_ids: torch.Tensor,
        past_key_values: DynamicCache,
        num_layers: int,
        capture_vis_slice: tuple[int, int] | None = None,
        capture_target_rel_indices: torch.Tensor | None = None,
        return_logits: bool = False,
    ) -> tuple[torch.Tensor | None, dict[int, np.ndarray]]:
        hidden_states = inputs_embeds
        past_seen = past_key_values.get_seq_length()
        q_len = hidden_states.shape[1]
        cache_position = torch.arange(past_seen, past_seen + q_len, device=hidden_states.device)
        full_attn_mask = torch.ones(
            (hidden_states.shape[0], past_seen + q_len),
            device=hidden_states.device,
            dtype=torch.long,
        )
        mask_kwargs = {
            "config": self._lm.config,
            "input_embeds": hidden_states,
            "attention_mask": full_attn_mask,
            "cache_position": cache_position,
            "past_key_values": past_key_values,
            "position_ids": None,
        }
        causal_mask_mapping = {"full_attention": create_causal_mask(**mask_kwargs)}
        if getattr(self._lm, "has_sliding_layers", False):
            causal_mask_mapping["sliding_attention"] = create_sliding_window_causal_mask(**mask_kwargs)
        position_embeddings = self._lm.rotary_emb(hidden_states, position_ids)

        captured: dict[int, np.ndarray] = {}
        for layer_idx in range(num_layers):
            layer = self._lm.layers[layer_idx]
            if (
                capture_vis_slice is not None
                and capture_target_rel_indices is not None
                and layer_idx in self.select_layers_0based
            ):
                normed = layer.input_layernorm(hidden_states)
                attn = layer.self_attn
                bsz = normed.shape[0]
                q = attn.q_proj(normed).view(bsz, q_len, -1, attn.head_dim).transpose(1, 2)
                k = attn.k_proj(normed).view(bsz, q_len, -1, attn.head_dim).transpose(1, 2)
                cos, sin = position_embeddings
                q, k = apply_multimodal_rotary_pos_emb(
                    q, k, cos, sin, attn.rope_scaling["mrope_section"]
                )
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
                scores = torch.matmul(q_sel, k_rep.transpose(2, 3)) * attn.scaling
                total_len = k_full.shape[2]
                pos_k = torch.arange(total_len, device=scores.device)[None, :]
                abs_t = (past_seen + capture_target_rel_indices)[:, None]
                scores = scores.masked_fill((pos_k > abs_t)[None, None, :, :], torch.finfo(scores.dtype).min)
                probs = torch.softmax(scores.float(), dim=-1)
                vs, ve = capture_vis_slice
                # Average across all N_h=28 attention heads -> [T_target, N_vis]
                captured[layer_idx] = probs[0, :, :, vs:ve].mean(dim=0).cpu().numpy()

            layer_out = layer(
                hidden_states,
                attention_mask=causal_mask_mapping[layer.attention_type],
                position_ids=None,
                past_key_values=past_key_values,
                use_cache=True,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
            )
            hidden_states = layer_out[0] if isinstance(layer_out, tuple) else layer_out

        logits = None
        if return_logits:
            hidden_states = self._lm.norm(hidden_states)
            logits = self.model.lm_head(hidden_states[:, -1:, :])[0, 0].float()
        return logits, captured

    @torch.inference_mode()
    def parse_entities(self, question: str) -> tuple[list[str], dict[str, Any]]:
        """1 text-only call to parse 1..3 concise attribute-noun phrases as JSON."""
        q_stem = clean_question_stem(question)
        prompt = ENTITY_PARSE_PROMPT_TEMPLATE.format(
            max_entities=self.cfg.max_entities,
            question=q_stem,
        )
        messages = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text], return_tensors="pt").to(self.device)
        out = self.model.generate(**inputs, max_new_tokens=48, do_sample=False)
        raw = self.processor.batch_decode(
            out[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True
        )[0].strip()
        entities = parse_entity_json_response(raw, max_entities=self.cfg.max_entities)
        return entities, {"calls": 1, "raw_entity_output": raw}

    @torch.inference_mode()
    def prefill_image_prefix(self, image: Image.Image, full_layers: bool = True) -> dict[str, Any]:
        """Encode full-resolution view once into a reusable DynamicCache."""
        num_layers = len(self._lm.layers) if full_layers else self._max_exit_layer
        inputs = self.processor(text=[self._prefix_str], images=[image], return_tensors="pt").to(self.device)
        input_ids = inputs["input_ids"]
        grid = inputs["image_grid_thw"]
        embeds = self._build_image_embeds(inputs)
        pos_ids, _ = self.model.model.get_rope_index(input_ids, grid, None, inputs.get("attention_mask"))
        ids_list = input_ids[0].tolist()
        vs = ids_list.index(VISION_START_TOKEN_ID) + 1
        ve = ids_list.index(VISION_END_TOKEN_ID)
        gh, gw = int(grid[0, 1].item()) // 2, int(grid[0, 2].item()) // 2

        cache = DynamicCache()
        self._run_lm_layers(embeds, pos_ids, cache, num_layers=num_layers, return_logits=False)
        return {
            "cache": cache,
            "prefix_len": input_ids.shape[1],
            "prefix_ids": input_ids,
            "prefix_grid": grid,
            "vis_slice": (vs, ve),
            "vis_tokens": ve - vs,
            "grid_hw": (gh, gw),
            "num_layers": num_layers,
        }

    @torch.inference_mode()
    def extract_entity_heatmap_cached(
        self,
        prefix_state: dict[str, Any],
        entity: str,
        sigma: float | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Short cached focus probe over reusable visual-prefix KV states."""
        cache: DynamicCache = prefix_state["cache"]
        plen: int = prefix_state["prefix_len"]
        _crop_cache(cache, plen)

        prompt = self.cfg.focus_prompt_template.format(entity=entity)
        suffix_str = self._suffix_template.replace("PLACEHOLDER", prompt)
        suf_ids = self.tokenizer(suffix_str, add_special_tokens=False, return_tensors="pt")["input_ids"].to(
            self.device
        )
        full_ids = torch.cat([prefix_state["prefix_ids"], suf_ids], dim=1)
        full_pos, _ = self.model.model.get_rope_index(
            full_ids, prefix_state["prefix_grid"], None, torch.ones_like(full_ids)
        )
        pos_ids = full_pos[:, :, plen:]

        bg_rel, ent_rel = locate_entity_and_bg_token_spans(
            self.tokenizer,
            suf_ids[0].tolist(),
            bg_prefix=self.cfg.background_prior_prefix,
            stop_token_ids=self._stop_ids,
        )
        all_rel = torch.tensor(bg_rel + ent_rel, device=self.device, dtype=torch.long)

        embeds = self._embed(suf_ids)
        _, captured = self._run_lm_layers(
            embeds,
            pos_ids,
            cache,
            num_layers=self._max_exit_layer,
            capture_vis_slice=prefix_state["vis_slice"],
            capture_target_rel_indices=all_rel,
            return_logits=False,
        )
        _crop_cache(cache, plen)

        gh, gw = prefix_state["grid_hw"]
        n_bg = len(bg_rel)
        layer_ent, layer_bg = [], []
        for li in self.select_layers_0based:
            mat = captured[li]
            layer_bg.append(mat[:n_bg].mean(axis=0).reshape(gh, gw))
            layer_ent.append(mat[n_bg:].mean(axis=0).reshape(gh, gw))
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
        """Paper Sec. 3.3 Eq. (3) & Rebuttal [1]: single batched Yes/No presence scoring
        across up to 4M original-image candidate crops.
        """
        if not items:
            return [], {"calls": 0, "vis_tokens": 0}
        texts, imgs = [], []
        for crop, entity in items:
            prompt = self.cfg.rerank_prompt_template.format(entity=entity)
            msg = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": crop},
                        {"type": "text", "text": prompt},
                    ],
                }
            ]
            texts.append(self.processor.apply_chat_template(msg, tokenize=False, add_generation_prompt=True))
            imgs.append(crop)

        self.tokenizer.padding_side = "left"
        inputs = self.processor(text=texts, images=imgs, padding=True, return_tensors="pt").to(self.device)
        tot_vis = int((inputs["input_ids"] == IMAGE_PAD_TOKEN_ID).sum().item())
        logits = self.model(**inputs, use_cache=False).logits[:, -1, :].float()

        scores: list[float] = []
        for i in range(len(items)):
            l_yes = float(torch.logsumexp(logits[i, self.yes_ids], dim=0).item())
            l_no = float(torch.logsumexp(logits[i, self.no_ids], dim=0).item())
            # Paper Sec. 3.3 Eq. (3): exp(l_Yes) / (exp(l_Yes) + exp(l_No))
            two_way = torch.softmax(torch.tensor([l_yes, l_no], dtype=torch.float32), dim=0)
            scores.append(float(two_way[0].item()))
        return scores, {"calls": 1, "vis_tokens": tot_vis}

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
        """Paper Sec. 3.4 Eq. (4) & Rebuttal [1]-[2]:
        Final Read reusing cached 28-layer KV states of original image I, supporting both
        greedy decoding with option-letter parsing and deterministic 1-token choice logits.
        """
        mode = decoding_mode or self.cfg.decoding_mode
        cache: DynamicCache = prefix_state["cache"]
        plen: int = prefix_state["prefix_len"]
        _crop_cache(cache, plen)

        prompt = (
            READ_JOINT_PROMPT_TEMPLATE.format(question=question.strip())
            if ev_image is not None
            else READ_SINGLE_PROMPT_TEMPLATE.format(question=question.strip())
        )

        if ev_image is not None:
            suf_text = "<|vision_start|><|image_pad|><|vision_end|>" + self._suffix_template.replace(
                "PLACEHOLDER", prompt
            )
            suf_inputs = self.processor(text=[suf_text], images=[ev_image], return_tensors="pt").to(self.device)
            suf_ids = suf_inputs["input_ids"]
            full_ids = torch.cat([prefix_state["prefix_ids"], suf_ids], dim=1)
            full_grid = torch.cat([prefix_state["prefix_grid"], suf_inputs["image_grid_thw"]], dim=0)
            full_pos, _ = self.model.model.get_rope_index(
                full_ids, full_grid, None, torch.ones_like(full_ids)
            )
            pos_ids = full_pos[:, :, plen:]
            embeds = self._build_image_embeds(suf_inputs)
            ev_vis_tokens = int((suf_ids == IMAGE_PAD_TOKEN_ID).sum().item())
        else:
            suf_text = self._suffix_template.replace("PLACEHOLDER", prompt)
            suf_ids = self.tokenizer(suf_text, add_special_tokens=False, return_tensors="pt")["input_ids"].to(
                self.device
            )
            full_ids = torch.cat([prefix_state["prefix_ids"], suf_ids], dim=1)
            full_pos, _ = self.model.model.get_rope_index(
                full_ids, prefix_state["prefix_grid"], None, torch.ones_like(full_ids)
            )
            pos_ids = full_pos[:, :, plen:]
            embeds = self._embed(suf_ids)
            ev_vis_tokens = 0

        first_logits, _ = self._run_lm_layers(
            embeds, pos_ids, cache, num_layers=len(self._lm.layers), return_logits=True
        )
        choice_scores = self._score_choice_logits(first_logits, choices)

        if mode == "choice_logit":
            _crop_cache(cache, plen)
            pred = max(choice_scores, key=choice_scores.get)
            return pred, {
                "calls": 1,
                "vis_tokens": ev_vis_tokens,
                "raw_answer": pred,
                "choice_scores": choice_scores,
                "decoding_mode": "choice_logit",
            }

        # Exact greedy autoregressive decoding reusing the active DynamicCache
        gen_token_ids: list[int] = []
        next_tok = int(torch.argmax(first_logits).item())
        next_pos_scalar = int(pos_ids.max().item()) + 1
        max_steps = max(1, self.cfg.max_new_tokens)

        for _ in range(max_steps):
            if next_tok in self._stop_ids:
                break
            gen_token_ids.append(next_tok)
            if len(gen_token_ids) >= max_steps:
                break
            tok_tensor = torch.tensor([[next_tok]], device=self.device, dtype=torch.long)
            tok_embeds = self._embed(tok_tensor)
            step_pos = torch.full((3, 1, 1), next_pos_scalar, device=self.device, dtype=pos_ids.dtype)
            step_logits, _ = self._run_lm_layers(
                tok_embeds, step_pos, cache, num_layers=len(self._lm.layers), return_logits=True
            )
            next_tok = int(torch.argmax(step_logits).item())
            next_pos_scalar += 1

        _crop_cache(cache, plen)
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
        """Direct unmodified base-model forward pass for baseline comparisons."""
        mode = decoding_mode or self.cfg.decoding_mode
        prompt = READ_SINGLE_PROMPT_TEMPLATE.format(question=question.strip())
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text], images=[image], return_tensors="pt").to(self.device)
        inputs.pop("mm_token_type_ids", None)
        vis_toks = int((inputs["input_ids"] == IMAGE_PAD_TOKEN_ID).sum().item())

        if mode == "choice_logit":
            logits = self.model(**inputs, use_cache=False).logits[0, -1].float()
            scores = self._score_choice_logits(logits, choices)
            pred = max(scores, key=scores.get)
            return pred, {"calls": 1, "vis_tokens": vis_toks, "raw_answer": pred, "choice_scores": scores}

        out = self.model.generate(**inputs, max_new_tokens=self.cfg.max_new_tokens, do_sample=False, use_cache=True)
        raw = self.processor.batch_decode(
            out[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True
        )[0].strip()
        pred = parse_option_letter(raw, choices)
        return pred, {"calls": 1, "vis_tokens": vis_toks, "raw_answer": raw}

"""Entity JSON parsing, entity subword-span matching, and unified option-letter parsing."""

from __future__ import annotations

import json
import re
from typing import Any


def clean_question_stem(question: str) -> str:
    """Extract the question stem prior to multiple-choice option lines."""
    lines = [ln.strip() for ln in question.strip().splitlines() if ln.strip()]
    stem_lines = []
    for ln in lines:
        if re.match(r"^(\(?[A-D]\)?[\.\):]\s+|Options?:)", ln, flags=re.IGNORECASE):
            break
        stem_lines.append(ln)
    return " ".join(stem_lines) if stem_lines else lines[0]


def parse_entity_json_response(raw_text: str, max_entities: int = 3) -> list[str]:
    """Parse JSON list of concise attribute-noun phrases returned by the frozen MLLM."""
    text = raw_text.strip()
    match = re.search(r"\[.*?\]", text, flags=re.DOTALL)
    candidates: list[str] = []
    if match:
        try:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, list):
                candidates = [str(item).strip() for item in parsed if str(item).strip()]
        except json.JSONDecodeError:
            pass
    deduped: list[str] = []
    seen: set[str] = set()
    for item in candidates:
        key = item.lower()
        if key and key not in seen:
            seen.add(key)
            deduped.append(item)
        if len(deduped) >= max_entities:
            break
    return deduped


def locate_entity_and_bg_token_spans(
    tokenizer: Any,
    suffix_ids_1d: list[int],
    bg_prefix: str = "Please focus on",
    stop_token_ids: set[int] | None = None,
) -> tuple[list[int], list[int]]:
    """Locate background-prior token indices ('Please focus on') and entity subword span e
    inside the focus prompt suffix 'Please focus on {e}.<|im_end|>...'.

    Matches Rebuttal [2]: after JSON parsing, entity tokens match the subword span of e
    after 'Please focus on' (excluding trailing punctuation and special end markers).
    """
    stop_ids = stop_token_ids or set()
    text_end = len(suffix_ids_1d)
    for idx, tid in enumerate(suffix_ids_1d):
        if tid in stop_ids:
            text_end = idx
            break

    # Trim leading whitespace/newline tokens if any exist before 'Please'
    prefix_toks = tokenizer.encode(bg_prefix, add_special_tokens=False)
    n_pref = min(len(prefix_toks), max(1, text_end - 1))
    bg_indices = list(range(0, n_pref))

    # Exclude trailing sentence period '.' token so entity span strictly covers e
    ent_end = text_end
    while ent_end > n_pref:
        decoded_tail = tokenizer.decode([suffix_ids_1d[ent_end - 1]], skip_special_tokens=False).strip()
        if decoded_tail in {".", "!", "?", ""}:
            ent_end -= 1
        else:
            break

    ent_indices = list(range(n_pref, ent_end))
    if not ent_indices:
        ent_indices = list(range(n_pref, text_end)) or bg_indices
    return bg_indices, ent_indices


def extract_choices_from_question(question: str) -> list[str]:
    """Infer valid option letters (A/B or A/B/C/D) from benchmark question text."""
    paren = sorted(set(re.findall(r"\(([A-D])\)", question)))
    if len(paren) >= 2:
        return paren
    dotted = sorted(set(re.findall(r"(?:^|\n)\s*([A-D])[\.\):]\s+", question)))
    if len(dotted) >= 2:
        return dotted
    return ["A", "B", "C", "D"]


def parse_option_letter(raw_answer: str, valid_choices: list[str] | None = None) -> str:
    """Unified option-letter parser across V*Bench, HR-Bench4K, and HR-Bench8K."""
    allowed = set(valid_choices or ["A", "B", "C", "D"])
    text = raw_answer.strip()
    if not text:
        return ""

    # 1. Explicit 'Answer is (X)' or standalone '(X)' / 'X'
    patterns = [
        r"(?i)(?:the\s+)?answer\s*(?:is|:)\s*\(?([A-D])\)?(?:\b|$)",
        r"^\s*\(?([A-D])\)?(?:[\.\):]|\s*$)",
        r"\(([A-D])\)",
        r"\b([A-D])\b",
    ]
    for pat in patterns:
        matches = [m.upper() for m in re.findall(pat, text) if m.upper() in allowed]
        if matches:
            return matches[-1] if pat == r"\b([A-D])\b" and "answer" in text.lower() else matches[0]
    return ""

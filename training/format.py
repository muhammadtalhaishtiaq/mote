"""Render Mote's conversations with the base model's own chat template and mark what the model learns.

Only assistant turns are learned (tool calls and final answers); the system prompt, the user's request and
tool results are context, so their tokens get label -100. The masks are found by rendering the conversation
turn by turn: the text the template adds for an assistant turn is the part to learn. If the template is not
prefix-consistent for a conversation (rare), that row is skipped and counted, never silently mis-masked.
"""

from __future__ import annotations

import copy
import json
import os
from typing import Any

IGNORE = -100
MAX_PROMPT_DRIFT = 64  # characters


def to_hf_messages(messages: list[dict]) -> list[dict]:
    """OpenAI-style rows -> the shape HF chat templates expect (arguments as dicts, no None content)."""
    out = []
    for m in copy.deepcopy(messages):
        if m.get("content") is None:
            m["content"] = ""
        for c in m.get("tool_calls") or []:
            fn = c.get("function", {})
            if isinstance(fn.get("arguments"), str):
                fn["arguments"] = json.loads(fn["arguments"] or "{}")
        out.append(m)
    return out


def render(tok: Any, messages: list[dict], tools: list[dict], generation_prompt: bool = False, **kw) -> str:
    return tok.apply_chat_template(
        messages, tools=tools, tokenize=False, add_generation_prompt=generation_prompt, **kw
    )


def assistant_spans(
    tok: Any, messages: list[dict], tools: list[dict], **kw
) -> tuple[str, list[tuple[int, int]]]:
    """Full rendered text and the character spans of every assistant turn."""
    full = render(tok, messages, tools, **kw)
    spans = []
    for i, m in enumerate(messages):
        if m["role"] != "assistant":
            continue
        before = render(tok, messages[:i], tools, generation_prompt=True, **kw)
        upto = render(tok, messages[: i + 1], tools, **kw)
        if not full.startswith(upto):
            raise ValueError("chat template is not prefix-consistent for this conversation")
        # The generation prompt may differ slightly from the rendered turn (e.g. an empty thinking block);
        # learn from where they part, but only if they part inside the generation prompt itself.
        k = len(os.path.commonprefix([before, upto]))
        if k < len(before) - MAX_PROMPT_DRIFT:
            raise ValueError("assistant turn does not start where the generation prompt ends")
        spans.append((k, len(upto)))
    return full, spans


def tokenize_row(tok: Any, row: dict, max_len: int, **kw) -> dict | None:
    """input_ids + labels (assistant tokens only). None if the row cannot be masked safely or is too long."""
    msgs = to_hf_messages(row["messages"])
    try:
        text, spans = assistant_spans(tok, msgs, row["tools"], **kw)
    except ValueError:
        return None
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, offsets = enc["input_ids"], enc["offset_mapping"]
    if len(ids) > max_len:
        return None
    labels = [IGNORE] * len(ids)
    for j, (a, b) in enumerate(offsets):
        if any(s <= a and b <= e and b > a for s, e in spans):
            labels[j] = ids[j]
    if all(x == IGNORE for x in labels):
        return None
    return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": labels}


def show_mask(tok: Any, sample: dict, width: int = 3000) -> str:
    """Human check: learned text inside [[ ]], context left plain."""
    out, learning = [], False
    for i, lab in zip(sample["input_ids"], sample["labels"], strict=True):
        if (lab != IGNORE) != learning:
            out.append("]]" if learning else "[[")
            learning = not learning
        out.append(tok.decode([i]))
    if learning:
        out.append("]]")
    return "".join(out)[-width:]

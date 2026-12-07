"""Run a Hugging Face model (optionally with a LoRA adapter) through Mote's own exam harness.

`HFRunner` has the same interface as the harness's other runners, so a checkpoint is graded by exactly the
same loop, tools and scorer as the Ollama runs. LFM3 writes tool calls as XML:

    <tool_call><function=search_notes><parameter=query>book club</parameter></function></tool_call>

which `parse_tool_calls` turns into {"name", "arguments"} dicts. A JSON body inside <tool_call> is accepted
too.
"""

from __future__ import annotations

import json
import re
from typing import Any

from evals.harness.runners import THINK_RE, Turn
from evals.tasks.schema import Task
from training.format import to_hf_messages

CALL_RE = re.compile(r"<tool_call>(.*?)(?:</tool_call>|$)", re.S)
FUNC_RE = re.compile(r"<function=([\w.-]+)>(.*?)(?:</function>|$)", re.S)
PARAM_RE = re.compile(r"<parameter=([\w.-]+)>(.*?)(?:</parameter>|(?=<parameter=)|$)", re.S)


def _value(raw: str) -> Any:
    raw = raw.strip()
    try:
        return json.loads(raw)
    except (json.JSONDecodeError, ValueError):
        return raw


def parse_tool_calls(text: str) -> tuple[str, list[dict]]:
    """(visible text without tool-call blocks, calls)."""
    calls: list[dict] = []
    for i, block in enumerate(CALL_RE.findall(text)):
        body = block.strip()
        if body.startswith("{"):
            try:
                obj = json.loads(body)
                args = obj.get("arguments", obj.get("parameters", {}))
                calls.append(
                    {
                        "id": f"call_{i}",
                        "name": obj["name"],
                        "arguments": json.loads(args) if isinstance(args, str) else args,
                    }
                )
                continue
            except (json.JSONDecodeError, KeyError, TypeError):
                pass
        for name, inner in FUNC_RE.findall(body):
            args = {k: _value(v) for k, v in PARAM_RE.findall(inner)}
            calls.append({"id": f"call_{len(calls)}", "name": name, "arguments": args})
    visible = CALL_RE.sub("", text).strip()
    return visible, calls


class HFRunner:
    """Greedy decoding (deterministic), thinking off by default, same 6-step limit as the harness."""

    def __init__(
        self, model: Any, tok: Any, name: str, max_new_tokens: int = 384, enable_thinking: bool = False
    ):
        self.model, self.tok, self.name = model, tok, name
        self.max_new_tokens, self.enable_thinking = max_new_tokens, enable_thinking

    def start(self, task: Task) -> None:
        pass

    def generate(self, messages: list[dict], tools: list[dict]) -> Turn:
        import torch

        text = self.tok.apply_chat_template(
            to_hf_messages(messages),
            tools=tools or None,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=self.enable_thinking,
        )
        enc = self.tok(text, return_tensors="pt", add_special_tokens=False).to(self.model.device)
        with torch.no_grad():
            out = self.model.generate(
                **enc,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=self.tok.pad_token_id or self.tok.eos_token_id,
            )
        raw = self.tok.decode(out[0][enc["input_ids"].shape[1] :], skip_special_tokens=False)
        for t in {self.tok.eos_token, self.tok.pad_token, "<|im_end|>", "<|endoftext|>"} - {None}:
            raw = raw.replace(t, "")
        thoughts = THINK_RE.findall(raw)
        raw = THINK_RE.sub("", raw)
        visible, calls = parse_tool_calls(raw)
        return Turn(visible or None, calls, "\n".join(thoughts) or None)

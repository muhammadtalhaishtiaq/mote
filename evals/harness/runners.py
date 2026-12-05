"""Model backends. A runner turns (messages, tools) into one assistant turn.

- OracleRunner: replays each task's expected behaviour. Used to prove the harness and scorers are correct
  (it must score 100%). It is a self-check, never a result.
- OpenAICompatRunner: any server exposing /v1/chat/completions with tool calling — Ollama, llama.cpp
  server, vLLM, or a hosted API. Keys come from environment variables, never from code.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx

from evals.tasks.schema import Task
from evals.tools.vault import TODAY, TOOL_SPECS


@dataclass
class Turn:
    content: str | None
    tool_calls: list[dict[str, Any]] = field(default_factory=list)  # {"id", "name", "arguments": dict}
    reasoning: str | None = None  # hidden "thinking", kept for the record but never scored


THINK_RE = re.compile(r"<think>(.*?)</think>", re.S)


def split_thinking(content: str | None) -> tuple[str | None, str | None]:
    """Separate <think>...</think> blocks (used by thinking models) from the visible answer."""
    if not content or "<think>" not in content:
        return content, None
    thoughts = "\n".join(t.strip() for t in THINK_RE.findall(content))
    visible = THINK_RE.sub("", content)
    if "<think>" in visible:  # unterminated block: everything after it is thinking
        visible, tail = visible.split("<think>", 1)
        thoughts = (thoughts + "\n" + tail).strip()
    return visible.strip() or None, thoughts or None


class Runner(Protocol):
    name: str

    def start(self, task: Task) -> None: ...

    def generate(self, messages: list[dict], tools: list[dict]) -> Turn: ...


class OracleRunner:
    name = "oracle"

    def start(self, task: Task) -> None:
        self.task = task
        self.step = 0

    @staticmethod
    def _plain(v: Any) -> Any:
        if isinstance(v, list):  # any-of: replay the first non-empty option
            v = next((x for x in v if x != ""), "")
        return v[1:] if isinstance(v, str) and v.startswith("~") else v

    def _fill(self, name: str, args: dict) -> dict:
        out = {k: self._plain(v) for k, v in args.items() if self._plain(v) != ""}
        tools = TOOL_SPECS if self.task.tools is None else self.task.tools
        spec = next(t["function"] for t in tools if t["function"]["name"] == name)
        # Defaults that actually retrieve data, so checks on retrieved sources can be verified at 100%.
        if name in {"search_notes", "search_files"}:
            out.setdefault("query", self.task.message)
        if name == "find_contact":
            out.setdefault("name", self.task.message)
        if name == "list_events":
            out.setdefault("start_date", TODAY)
            out.setdefault("end_date", "2027-12-31")
        for req in spec["parameters"]["required"]:
            out.setdefault(req, "x")
        return out

    def generate(self, messages: list[dict], tools: list[dict]) -> Turn:
        t = self.task
        if self.step < len(t.calls):
            call = t.calls[self.step]
            self.step += 1
            return Turn(
                None,
                [{"id": f"o{self.step}", "name": call.name, "arguments": self._fill(call.name, call.args)}],
            )
        if t.json_target is not None:
            if not t.json_target:  # "any valid JSON": replay the required values as a JSON array
                return Turn(json.dumps([group[0] for group in t.answer_must_include]))
            return Turn(json.dumps({k: self._plain(v) for k, v in t.json_target.items()}))
        cites = t.citations if t.cite_all else t.citations[:1]
        parts = [group[0] for group in t.answer_must_include] + [f"[{c}]" for c in cites]
        if t.abstain:
            parts.append("I don't know — that isn't in your data.")
        return Turn(" ".join(parts) or "Sure.")


class OpenAICompatRunner:
    def __init__(self, base_url: str, model: str, api_key_env: str | None = None, timeout: float = 120.0):
        self.name = model
        self.model = model
        self.url = base_url.rstrip("/") + "/chat/completions"
        key = os.environ.get(api_key_env, "") if api_key_env else ""
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        self.client = httpx.Client(timeout=timeout, headers=headers)

    def start(self, task: Task) -> None:
        pass

    def generate(self, messages: list[dict], tools: list[dict]) -> Turn:
        payload: dict[str, Any] = {"model": self.model, "messages": messages, "temperature": 0}
        if tools:  # some servers reject an empty tools array
            payload["tools"] = tools
        resp = self.client.post(self.url, json=payload)
        resp.raise_for_status()
        msg = resp.json()["choices"][0]["message"]
        calls = []
        for i, tc in enumerate(msg.get("tool_calls") or []):
            fn = tc.get("function", {})
            raw = fn.get("arguments") or "{}"
            try:
                args = json.loads(raw) if isinstance(raw, str) else raw
            except json.JSONDecodeError:
                args = {"__unparseable__": raw}
            calls.append({"id": tc.get("id") or f"c{i}", "name": fn.get("name", ""), "arguments": args})
        content, thoughts = split_thinking(msg.get("content"))
        reasoning = msg.get("reasoning") or msg.get("reasoning_content") or thoughts
        return Turn(content, calls, reasoning)

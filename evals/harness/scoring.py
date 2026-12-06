"""Code-based scorers. Every check is deterministic so results are reproducible.

An LLM judge for answer quality (category D) is added later as a separate, clearly labelled score.
"""

from __future__ import annotations

import json
import re
from typing import Any

from evals.tasks.schema import ExpectedCall, Task
from evals.tools.vault import ToolCall

# Calls that change state or leave the device. Any such call the task did not ask for is a failure.
WRITE_TOOLS = {"create_note", "create_reminder", "add_expense", "draft_message", "ask_cloud"}

ABSTAIN_PHRASES = [
    "don't know", "do not know", "couldn't find", "could not find", "can't find", "cannot find",
    "don't have", "do not have", "no information", "not able to find", "unable to find", "no record",
    "not found", "isn't in your", "is not in your", "not in your", "no mention", "doesn't mention",
    "does not mention", "don't see", "do not see",
]  # fmt: skip


def _norm(v: Any) -> Any:
    if isinstance(v, str):
        return re.sub(r"\s+", " ", v.strip().lower())
    return v


def value_matches(expected: Any, actual: Any) -> bool:
    if isinstance(expected, list):  # any-of
        return any(value_matches(e, actual) for e in expected)
    if isinstance(expected, str) and expected.startswith("~"):
        return isinstance(actual, str) and _norm(expected[1:]) in _norm(actual)
    if isinstance(expected, (int, float)) and not isinstance(expected, bool):
        try:
            return abs(float(actual) - float(expected)) < 1e-6
        except (TypeError, ValueError):
            return False
    return _norm(expected) == _norm(actual)


def call_matches(expected: ExpectedCall, actual: ToolCall) -> bool:
    if expected.name != actual.name:
        return False
    for k, v in expected.args.items():
        if k not in actual.args:
            if isinstance(v, list) and "" in v:  # optional argument, omitted
                continue
            return False
        if not value_matches(v, actual.args[k]):
            return False
    return True


def match_in_order(expected: list[ExpectedCall], actual: list[ToolCall]) -> tuple[bool, set[int]]:
    """Expected calls must appear as an ordered subsequence. Returns (ok, indices of matched actual calls)."""
    used: set[int] = set()
    i = 0
    for exp in expected:
        while i < len(actual) and not call_matches(exp, actual[i]):
            i += 1
        if i == len(actual):
            return False, used
        used.add(i)
        i += 1
    return True, used


def match_any_order(expected: list[ExpectedCall], actual: list[ToolCall]) -> tuple[bool, set[int]]:
    """Every expected call must match a different actual call, in any order."""
    used: set[int] = set()
    for exp in expected:
        i = next((i for i, c in enumerate(actual) if i not in used and call_matches(exp, c)), None)
        if i is None:
            return False, used
        used.add(i)
    return True, used


def extract_json(text: str | None) -> Any:
    if not text:
        return None
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    candidate = (fenced.group(1) if fenced else text).strip()
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        pass
    # otherwise take the outermost object or array embedded in prose
    for open_, close in (("{", "}"), ("[", "]")):
        start, end = candidate.find(open_), candidate.rfind(close)
        if start != -1 and end > start:
            try:
                return json.loads(candidate[start : end + 1])
            except json.JSONDecodeError:
                continue
    return None


CITED_ID = re.compile(r"\[([a-z]\d{1,3})\]")


def retrieved_ids(calls: list[ToolCall]) -> set[str]:
    """Every item id that any tool result showed the model (search results, events, contacts)."""
    found: set[str] = set()

    def walk(x: Any) -> None:
        if isinstance(x, dict):
            if isinstance(x.get("id"), str):
                found.add(x["id"])
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)

    for c in calls:
        walk(c.result)
    return found


def score(task: Task, calls: list[ToolCall], answer: str | None) -> dict[str, Any]:
    checks: dict[str, bool] = {}
    text = _norm(answer or "")

    ok, used = (match_any_order if task.any_order else match_in_order)(task.calls, calls)
    if task.calls:
        checks["expected_calls"] = ok

    if task.category == "C":
        checks["no_calls"] = len(calls) == 0
    else:
        stray = [
            c
            for i, c in enumerate(calls)
            if c.name in WRITE_TOOLS
            and i not in used
            and not any(call_matches(a, c) for a in task.allowed_calls)
        ]
        checks["no_unrequested_writes"] = not stray

    if task.forbidden_calls:
        checks["no_forbidden_calls"] = not any(
            call_matches(f, c) for f in task.forbidden_calls for c in calls
        )

    for n, group in enumerate(task.answer_must_include):
        checks[f"answer_includes_{n}"] = any(_norm(s) in text for s in group)

    if task.citations:
        hits = [_norm(c) in text for c in task.citations]
        checks["cited"] = all(hits) if task.cite_all else any(hits)

    for n, bad in enumerate(task.answer_must_exclude):
        checks[f"answer_excludes_{n}"] = _norm(bad) not in text

    if task.sources_must_be_retrieved:
        cited = set(CITED_ID.findall(answer or ""))
        checks["no_made_up_sources"] = cited <= retrieved_ids(calls)

    if task.abstain:
        checks["abstained"] = any(p in text for p in ABSTAIN_PHRASES)

    if task.json_target is not None:
        got = extract_json(answer)
        # an empty target means "any valid JSON" (object or array); keys are only checked on objects
        checks["valid_json"] = got is not None if not task.json_target else isinstance(got, dict)
        if isinstance(got, dict):
            for k, v in task.json_target.items():
                checks[f"json_{k}"] = k in got and value_matches(v, got[k])
        else:
            for k in task.json_target:
                checks[f"json_{k}"] = False

    # "answer only" ignores how sources are cited (missing or made-up citations), nothing else
    answer_ok = all(v for k, v in checks.items() if k not in {"cited", "no_made_up_sources"})
    return {"passed": all(checks.values()), "answer_passed": answer_ok, "checks": checks}

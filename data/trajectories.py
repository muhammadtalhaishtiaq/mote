"""Turn training scenarios into full conversations, run on the same simulated phone as the exam.

For each scenario: system prompt + user message, then each planned tool call as an assistant turn followed by
the real tool result from `VaultEnv`, then a final answer. Every conversation is graded by Mote's own scorer
before it can enter the dataset, so a template bug can never become training data.

    python -m data.trajectories --scenarios data/build/scenarios.jsonl --out data/build/drafts.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from evals.harness.scoring import score
from evals.tasks.schema import Task
from evals.tools.vault import SYSTEM_PROMPT, TOOL_SPECS, VaultEnv

TASK_FIELDS = set(Task.model_fields)


def as_task(s: dict) -> Task:
    return Task(**{k: v for k, v in s.items() if k in TASK_FIELDS})


def build(s: dict) -> tuple[list[dict], list]:
    """Conversation up to (not including) the final answer, and the executed calls."""
    env = VaultEnv.from_setup(s.get("setup"))
    msgs: list[dict] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": s["message"]},
    ]
    for i, step in enumerate(s["plan"], 1):
        cid = f"call_{i}"
        fn = {"name": step["name"], "arguments": json.dumps(step["args"])}
        msgs.append(
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": cid, "type": "function", "function": fn}],
            }
        )
        msgs.append({"role": "tool", "tool_call_id": cid, "content": env.execute(step["name"], step["args"])})
    return msgs, env.calls


def check(s: dict, answer: str) -> dict:
    """Mote's scorer on a candidate final answer for this scenario."""
    _, calls = build(s)
    return score(as_task(s), calls, answer)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--scenarios", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    rows, bad = [], []
    for line in Path(a.scenarios).read_text().splitlines():
        s = json.loads(line)
        msgs, _ = build(s)
        res = check(s, s["reference"])
        if not res["passed"]:
            bad.append((s["id"], s["tags"][0], [k for k, v in res["checks"].items() if not v]))
            continue
        rows.append({"id": s["id"], "scenario": s, "messages": msgs})
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"{len(rows)} drafts written; {len(bad)} scenarios failed their own reference check")
    for b in bad[:20]:
        print("  FAIL", b)
    if bad:
        raise SystemExit(1)


if __name__ == "__main__":
    main()


__all__ = ["TOOL_SPECS", "build", "check", "as_task"]

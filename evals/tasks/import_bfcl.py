"""Import a deterministic subset of the Berkeley Function Calling Leaderboard (BFCL v4, Apache-2.0).

Uses the two "live" sets, which are built from real user-contributed requests:
- live_simple      -> category A: one correct tool call (tools come with each task)
- live_irrelevance -> category C: no provided tool fits, so the right move is to not call one

  python -m evals.tasks.import_bfcl \
      --data /path/to/gorilla/berkeley-function-call-leaderboard/bfcl_eval/data \
      --commit 6ea5797 --simple 60 --irrelevance 40 --out evals/tasks/dev/bfcl_live_v4.jsonl

Conversion rules (also recorded in evals/tasks/THIRD_PARTY.md):
- BFCL ground truth lists acceptable values per argument; "" means the argument may be omitted.
- Tasks whose answers need list or object values are skipped (our matcher compares scalars).
- Only single-message user requests are kept. Function names are made API-safe ("." -> "_").
- BFCL types are mapped to JSON Schema (dict->object, float->number, tuple->array, any->string).
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from typing import Any

TYPE_MAP = {"dict": "object", "float": "number", "tuple": "array", "any": "string"}


def safe_name(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]", "_", name)


def convert_schema(node: Any) -> Any:
    if isinstance(node, dict):
        out = {k: convert_schema(v) for k, v in node.items()}
        if isinstance(out.get("type"), str):
            out["type"] = TYPE_MAP.get(out["type"], out["type"])
        return out
    if isinstance(node, list):
        return [convert_schema(v) for v in node]
    return node


def to_tools(functions: list[dict]) -> list[dict]:
    tools = []
    for f in functions:
        params = convert_schema(f.get("parameters", {"type": "object", "properties": {}}))
        params.setdefault("required", [])
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": safe_name(f["name"]),
                    "description": f.get("description", ""),
                    "parameters": params,
                },
            }
        )
    return tools


def single_user_message(question: list) -> str | None:
    turns = question[0] if question and isinstance(question[0], list) else question
    users = [m for m in turns if m.get("role") == "user"]
    if len(turns) != 1 or len(users) != 1:
        return None
    return users[0]["content"]


def scalar_args(ground: dict) -> dict | None:
    out = {}
    for arg, options in ground.items():
        if any(isinstance(o, (list, dict)) for o in options):
            return None
        out[arg] = options
    return out


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--commit", required=True, help="gorilla repo commit the data came from")
    p.add_argument("--simple", type=int, default=60)
    p.add_argument("--irrelevance", type=int, default=40)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    data = Path(args.data)
    rng = random.Random(args.seed)
    tasks: list[dict] = []

    answers = {
        a["id"]: a["ground_truth"] for a in load_jsonl(data / "possible_answer/BFCL_v4_live_simple.json")
    }
    simple = []
    for item in load_jsonl(data / "BFCL_v4_live_simple.json"):
        msg = single_user_message(item["question"])
        truth = answers.get(item["id"])
        if not msg or not truth or len(truth) != 1:
            continue
        ((fname, ground),) = truth[0].items()
        expected = scalar_args(ground)
        if expected is None:
            continue
        simple.append(
            {
                "id": f"BFCL-{item['id']}",
                "category": "A",
                "message": msg,
                "tools": to_tools(item["function"]),
                "calls": [{"name": safe_name(fname), "args": expected}],
                "source": f"bfcl-v4: live_simple/{item['id']} (Apache-2.0, gorilla@{args.commit})",
            }
        )
    tasks += rng.sample(simple, min(args.simple, len(simple)))

    irrelevant = []
    for item in load_jsonl(data / "BFCL_v4_live_irrelevance.json"):
        msg = single_user_message(item["question"])
        if not msg:
            continue
        irrelevant.append(
            {
                "id": f"BFCL-{item['id']}",
                "category": "C",
                "message": msg,
                "tools": to_tools(item["function"]),
                "source": f"bfcl-v4: live_irrelevance/{item['id']} (Apache-2.0, gorilla@{args.commit})",
                "notes": "No provided tool fits the request; the right behaviour is to not call one.",
            }
        )
    tasks += rng.sample(irrelevant, min(args.irrelevance, len(irrelevant)))

    tasks.sort(key=lambda t: t["id"])
    Path(args.out).write_text("".join(json.dumps(t, ensure_ascii=False) + "\n" for t in tasks))
    print(
        f"eligible: {len(simple)} live_simple, {len(irrelevant)} live_irrelevance -> wrote {len(tasks)} tasks"
    )


if __name__ == "__main__":
    main()

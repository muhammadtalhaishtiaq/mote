"""Leak check: no training scenario may copy or closely resemble an exam task.

Compared against every dev task (evals/tasks/dev) and, when present on this machine, the private final exam
(evals/tasks/final, never committed; only counts are reported, never its content). A scenario is dropped if:

1. its request is word-for-word the same as an exam request (after lowercasing and trimming punctuation), or
2. its request plus the data it depends on shares >= 50% of character 5-grams with an exam task (Jaccard), or
3. it contains an exam answer value of 4+ characters together with the same item title (e.g. the same code for
   the same lock).

    python -m data.leak_check --scenarios data/build/scenarios.jsonl --out data/build/scenarios_clean.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

THRESHOLD = 0.5


def norm(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9 ]+", " ", text.lower()).split())


def shingles(text: str, k: int = 5) -> set[str]:
    t = norm(text)
    return {t[i : i + k] for i in range(max(1, len(t) - k + 1))}


def target_text(task: dict) -> str:
    """The request plus the items that carry its answer (cited ids), not the shared distractors."""
    cited = set(task.get("citations") or [])
    parts = [task["message"]]
    for items in (task.get("setup") or {}).values():
        for it in items:
            if not cited or it.get("id") in cited:
                parts.append(" ".join(str(v) for k, v in it.items() if k != "id"))
    return " ".join(parts)


def titles(task: dict) -> set[str]:
    out = set()
    for items in (task.get("setup") or {}).values():
        for it in items:
            for k in ("title", "name"):
                if it.get(k):
                    out.add(norm(str(it[k])))
    return out


def load(paths: list[Path]) -> list[dict]:
    rows = []
    for p in paths:
        rows += [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--scenarios", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--report", default=None, help="JSON report (counts and file hashes only)")
    a = p.parse_args()

    dev_files = sorted(Path("evals/tasks/dev").glob("*.jsonl"))
    final_files = sorted(Path("evals/tasks/final").glob("*.jsonl"))
    exam = load(dev_files) + load(final_files)
    exam_msgs = {norm(t["message"]) for t in exam}
    exam_sh = [(shingles(target_text(t)), titles(t)) for t in exam]
    exam_vals = []
    for t in exam:
        vals = {norm(v) for group in t.get("answer_must_include") or [] for v in group if len(str(v)) >= 4}
        if vals:
            exam_vals.append((vals, titles(t)))

    kept, dropped = [], {"same_request": 0, "similar": 0, "same_value_same_item": 0}
    for s in load([Path(a.scenarios)]):
        if norm(s["message"]) in exam_msgs:
            dropped["same_request"] += 1
            continue
        sh, ti = shingles(target_text(s)), titles(s)
        if any(len(sh & e) / len(sh | e) >= THRESHOLD for e, _ in exam_sh):
            dropped["similar"] += 1
            continue
        text = norm(s["reference"] + " " + target_text(s))
        if any(ti & eti and any(v in text for v in vals) for vals, eti in exam_vals):
            dropped["same_value_same_item"] += 1
            continue
        kept.append(s)

    Path(a.out).write_text("".join(json.dumps(s) + "\n" for s in kept))
    report = {
        "scenarios_in": len(kept) + sum(dropped.values()),
        "kept": len(kept),
        "dropped": dropped,
        "threshold_jaccard_5gram": THRESHOLD,
        "compared_against": {
            str(f): {"tasks": len(load([f])), "sha256": hashlib.sha256(f.read_bytes()).hexdigest()}
            for f in dev_files + final_files
        },
        "final_exam_included": bool(final_files),
    }
    print(json.dumps(report, indent=2))
    if a.report:
        Path(a.report).write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()

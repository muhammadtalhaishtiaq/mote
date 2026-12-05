"""Step 2 error analysis: how each model fails on grounded questions.

A grounded task is any task whose answer must cite a note, file or event (its `citations` field is set).
For every model in a run, each grounded task gets exactly one label, checked in this order:

    pass                         right fact and names the right source
    did not look it up           never called a read tool (notes, files, calendar, contacts)
    looked, date maths wrong     read the right item but miscalculated a date from it
    looked, fact wrong/missing   read but answered without the required fact
    fact right, source not named the answer is correct but the right id appears nowhere in it
    other                        e.g. failed only because of an unrequested action

It also counts answers that cite, in [n3] form, an id that no tool returned in that conversation (made-up
sources).

    python -m evals.analyze_grounding --run <run>/regraded_v0.6 [--out grounding.json]
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from evals.tasks.schema import load_tasks

READ_TOOLS = {"search_notes", "search_files", "list_events", "find_contact"}
LABELS = [
    "pass",
    "did not look it up",
    "looked, date maths wrong",
    "looked, fact wrong/missing",
    "fact right, source not named",
    "other",
]
BRACKET_ID = re.compile(r"\[([nfec]\d{1,3})\]")


# Tasks whose answer is a date computed from the data, not copied: the "date_math" tag, plus two older tasks.
LEGACY_DATE_MATH = {"D01", "H25"}


def label(row: dict, task) -> str:
    checks = row["checks"]
    if row["passed"]:
        return "pass"
    if not any(c["name"] in READ_TOOLS for c in row["calls"]):
        return "did not look it up"
    facts_ok = all(v for k, v in checks.items() if k.startswith("answer_includes_"))
    if not facts_ok:
        date_math = "date_math" in task.tags or task.id in LEGACY_DATE_MATH
        return "looked, date maths wrong" if date_math else "looked, fact wrong/missing"
    if not checks.get("cited", True):
        return "fact right, source not named"
    return "other"


def retrieved_ids(row: dict) -> set[str]:
    ids: set[str] = set()
    for m in row.get("transcript", []):
        if m.get("role") == "tool":
            ids |= set(re.findall(r'"id": "([nfec]\d+)"', m.get("content") or ""))
    return ids


def analyze(run: Path, tasks_path: str) -> dict:
    tasks = {t.id: t for t in load_tasks(tasks_path)}
    report = {}
    for model_dir in sorted(p for p in run.iterdir() if (p / "results.jsonl").exists()):
        rows = [json.loads(x) for x in (model_dir / "results.jsonl").read_text().splitlines() if x.strip()]
        rows = [r for r in rows if not r.get("needs_judge") and not r.get("disputed")]
        grounded = [r for r in rows if tasks[r["id"]].citations]
        counts = Counter(label(r, tasks[r["id"]]) for r in grounded)
        citing = [r for r in rows if BRACKET_ID.search(r.get("answer") or "")]
        made_up = [r for r in citing if set(BRACKET_ID.findall(r["answer"])) - retrieved_ids(r)]
        report[model_dir.name] = {
            "grounded_n": len(grounded),
            "grounded_pass_rate": round(counts["pass"] / len(grounded), 3) if grounded else None,
            "labels": {k: counts.get(k, 0) for k in LABELS},
            "bracket_citations": len(citing),
            "made_up_citations": len(made_up),
            "made_up_examples": [r["id"] for r in made_up[:5]],
        }
    return report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run", required=True)
    p.add_argument("--tasks", default="evals/tasks/dev")
    p.add_argument("--out", default=None)
    args = p.parse_args()
    report = analyze(Path(args.run), args.tasks)
    for model, r in report.items():
        print(f"\n{model}: grounded full pass {r['grounded_pass_rate']:.0%} (n={r['grounded_n']})")
        for k in LABELS:
            print(f"  {r['labels'][k]:3d}  {k}")
        made_up, citing = r["made_up_citations"], r["bracket_citations"]
        print(f"  made-up [id] citations: {made_up} of {citing} answers citing in [id] form")
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()

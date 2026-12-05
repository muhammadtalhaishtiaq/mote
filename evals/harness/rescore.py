"""Re-grade a finished run against the current task files, without running the model again.

Every run saves each task's tool calls and final answer. When only the grading changes (an answer key is
fixed, a task is marked disputed, a new metric is added), the saved answers can be scored again. The model's
outputs are never changed. Re-grading is refused for a task whose message differs from what the model saw,
because then the old answer no longer belongs to the task.

    python -m evals.harness.rescore --run evals/results/<run>/<model> --out <new folder>
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from evals.harness.manifest import build_manifest, sha256_file
from evals.harness.run import print_summary, summarize
from evals.harness.scoring import score
from evals.tasks.schema import load_tasks
from evals.tools.vault import ToolCall


def _load(text: str | None):
    try:
        return json.loads(text or "")
    except json.JSONDecodeError:
        return None


def rescore_rows(rows: list[dict], tasks_path: str) -> list[dict]:
    tasks = {t.id: t for t in load_tasks(tasks_path)}
    out = []
    for r in rows:
        task = tasks.get(r["id"])
        if task is None:
            raise SystemExit(f"task {r['id']} is not in {tasks_path}")
        first_user = next((m["content"] for m in r.get("transcript", []) if m.get("role") == "user"), None)
        if first_user is not None and first_user != task.message:
            raise SystemExit(f"task {r['id']}: the message changed since this run; it must be run again")
        # tool results, in call order, come back from the transcript (needed by the made-up-source check)
        results = [_load(m.get("content")) for m in r.get("transcript", []) if m.get("role") == "tool"]
        calls = [
            ToolCall(name=c["name"], args=c["args"], result=results[i] if i < len(results) else None)
            for i, c in enumerate(r["calls"])
        ]
        result = score(task, calls, r["answer"])
        if r.get("error"):
            result["passed"] = result["answer_passed"] = False
        out.append(
            {
                **r,
                "needs_judge": task.needs_judge,
                "disputed": bool(task.disputed),
                "passed": result["passed"],
                "answer_passed": result["answer_passed"],
                "checks": result["checks"],
            }
        )
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run", required=True, help="folder with the original results.jsonl and manifest.json")
    p.add_argument("--tasks", default="evals/tasks/dev")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    src = Path(args.run)
    original = json.loads((src / "manifest.json").read_text())
    rows = [json.loads(line) for line in (src / "results.jsonl").read_text().splitlines() if line.strip()]
    new_rows = rescore_rows(rows, args.tasks)
    summary = {"runner": original["model"]["name"], "tasks": args.tasks, **summarize(new_rows)}

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    text = "\n".join(json.dumps(r) for r in new_rows) + "\n"
    (out / "results.jsonl").write_text(text)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    manifest = build_manifest(
        runner="rescore",
        model=original["model"]["name"],
        base_url=None,
        tasks_path=args.tasks,
        max_steps=original["settings"]["max_steps"],
        notes=original.get("notes", ""),
    )
    # The model ran under the original manifest; this one records only the new grading.
    manifest["model"] = original["model"]
    manifest["hardware"] = original.get("hardware")
    manifest["rescored_from"] = {
        "run_dir": str(src),
        "original_manifest_sha256": sha256_file(src / "manifest.json"),
        "original_results_sha256": original["outputs"]["results_sha256"],
        "original_code": original["code"],
        "original_tasks": original["tasks"],
        "original_created_utc": original["created_utc"],
    }
    manifest["outputs"] = {
        "results_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "pass_rate": summary["pass_rate"],
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print_summary(f"{original['model']['name']} (re-graded)", summary)


if __name__ == "__main__":
    main()

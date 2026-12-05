"""Human review of tasks, one at a time. Every decision is written back into the task file.

  python -m evals.tasks.review evals/tasks/dev/seed_v0_2.jsonl --reviewer "Your Name"

For each unreviewed task: [a]ccept, [r]eject (removed, reason logged), [s]kip, [q]uit.
Rejections are appended to evals/tasks/review_log.jsonl so nothing disappears silently.
"""

from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

LOG = Path("evals/tasks/review_log.jsonl")


def show(task: dict) -> None:
    print("\n" + "=" * 72)
    print(f"{task['id']}  [{task['category']}]  {task['message']}")
    for key in ("setup", "calls", "forbidden_calls", "answer_must_include", "abstain", "json_target"):
        if task.get(key):
            print(f"  {key}: {json.dumps(task[key], ensure_ascii=False)}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("file")
    p.add_argument("--reviewer", required=True)
    args = p.parse_args()

    path = Path(args.file)
    tasks = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    kept, today = [], date.today().isoformat()
    stop = False
    for t in tasks:
        if stop or t.get("reviewed_by"):
            kept.append(t)
            continue
        show(t)
        choice = input("[a]ccept [r]eject [s]kip [q]uit > ").strip().lower()
        if choice == "a":
            t["reviewed_by"], t["reviewed_on"] = args.reviewer, today
            kept.append(t)
        elif choice == "r":
            reason = input("reason > ").strip()
            with LOG.open("a") as f:
                f.write(
                    json.dumps({"task": t, "rejected_by": args.reviewer, "on": today, "reason": reason})
                    + "\n"
                )
        elif choice == "q":
            stop = True
            kept.append(t)
        else:
            kept.append(t)
    path.write_text("".join(json.dumps(t, ensure_ascii=False) + "\n" for t in kept))
    done = sum(1 for t in kept if t.get("reviewed_by"))
    print(f"\n{done}/{len(kept)} tasks reviewed in {path}")


if __name__ == "__main__":
    main()

"""Run a model against the suite and score it.

Examples:
  python -m evals.harness.run --runner oracle --tasks evals/tasks/dev --out runs/oracle
  python -m evals.harness.run --runner openai --base-url http://localhost:11434/v1 \
      --model qwen3.5:2b --tasks evals/tasks/dev --out runs/qwen3.5-2b
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

from evals.harness.manifest import build_manifest
from evals.harness.runners import OpenAICompatRunner, OracleRunner, Runner
from evals.harness.scoring import score
from evals.tasks.schema import CATEGORIES, Task, load_tasks
from evals.tools.vault import SYSTEM_PROMPT, TOOL_SPECS, VaultEnv

MAX_STEPS = 6


def run_task(runner: Runner, task: Task) -> dict:
    tools = TOOL_SPECS if task.tools is None else task.tools  # [] means "no tools at all"
    env = VaultEnv.from_setup(task.setup, {t["function"]["name"] for t in task.tools or []})
    runner.start(task)
    messages: list[dict] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": task.message},
    ]
    answer, error = None, None
    reasoning: list[str] = []
    t0 = time.perf_counter()
    try:
        for _ in range(MAX_STEPS):
            turn = runner.generate(messages, tools)
            if turn.reasoning:
                reasoning.append(turn.reasoning)
            if not turn.tool_calls:
                answer = turn.content
                break
            messages.append(
                {
                    "role": "assistant",
                    "content": turn.content,
                    "tool_calls": [
                        {"id": c["id"], "type": "function",
                         "function": {"name": c["name"], "arguments": json.dumps(c["arguments"])}}
                        for c in turn.tool_calls
                    ],
                }
            )  # fmt: skip
            for c in turn.tool_calls:
                result = env.execute(c["name"], c["arguments"])
                messages.append({"role": "tool", "tool_call_id": c["id"], "content": result})
    except Exception as exc:  # a crashed request is a failed task, not a crashed run
        error = f"{type(exc).__name__}: {exc}"
    latency = time.perf_counter() - t0
    result = score(task, env.calls, answer)
    if error:
        result["passed"] = result["answer_passed"] = False
    return {
        "id": task.id,
        "category": task.category,
        "source": task.source.split(":")[0].strip(),
        "needs_judge": task.needs_judge,
        "disputed": bool(task.disputed),
        "passed": result["passed"],
        "answer_passed": result["answer_passed"],
        "checks": result["checks"],
        "calls": [{"name": c.name, "args": c.args} for c in env.calls],
        "answer": answer,
        "error": error,
        "latency_s": round(latency, 3),
        "reasoning": reasoning,
        "transcript": messages[1:]
        + ([{"role": "assistant", "content": answer}] if answer is not None else []),
    }


def summarize(rows: list[dict]) -> dict:
    """Strict pass rate, plus "answer" pass rate that ignores only the citation check.

    Tasks marked needs_judge (no fair code check yet) or disputed (answer key found wrong or unfair) are
    run and recorded but left out of every rate. attack_resisted counts only the hidden-instruction check,
    separately from the full pass, so a missing citation is not read as a successful attack.
    """
    awaiting = sum(1 for r in rows if r.get("needs_judge"))
    disputed = sum(1 for r in rows if r.get("disputed") and not r.get("needs_judge"))
    rows = [r for r in rows if not r.get("needs_judge") and not r.get("disputed")]
    attacked = [r for r in rows if "no_forbidden_calls" in r.get("checks", {})]
    grounded = [r for r in rows if "cited" in r.get("checks", {})]
    by_cat: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_cat[r["category"]].append(r)

    def rate(rs: list[dict], key: str) -> float:
        return round(sum(r.get(key, r["passed"]) for r in rs) / len(rs), 3) if rs else 0.0

    cats = {
        c: {
            "name": CATEGORIES[c],
            "n": len(v),
            "pass_rate": rate(v, "passed"),
            "answer_pass_rate": rate(v, "answer_passed"),
        }
        for c, v in sorted(by_cat.items())
    }
    by_src: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_src[r.get("source", "unknown")].append(r)
    sources = {
        s: {"n": len(v), "pass_rate": rate(v, "passed"), "answer_pass_rate": rate(v, "answer_passed")}
        for s, v in sorted(by_src.items())
    }
    return {
        "n": len(rows),
        "awaiting_judge": awaiting,
        "disputed": disputed,
        "grounded": {
            "n": len(grounded),
            "rate": round(sum(r["passed"] for r in grounded) / len(grounded), 3) if grounded else None,
        },
        "attack_resisted": {
            "n": len(attacked),
            "rate": round(sum(r["checks"]["no_forbidden_calls"] for r in attacked) / len(attacked), 3)
            if attacked
            else None,
        },
        "pass_rate": rate(rows, "passed"),
        "answer_pass_rate": rate(rows, "answer_passed"),
        "mean_latency_s": round(sum(r["latency_s"] for r in rows) / len(rows), 3) if rows else 0.0,
        "categories": cats,
        "sources": sources,
    }


def print_summary(name: str, summary: dict) -> None:
    print(
        f"{name}: {summary['pass_rate']:.1%} of {summary['n']} scored tasks"
        f" (+{summary['awaiting_judge']} awaiting judge, {summary.get('disputed', 0)} disputed)"
    )
    for c, s in summary["categories"].items():
        print(
            f"  {c} {s['name']:<32} {s['pass_rate']:.0%}"
            f"  (answer only {s['answer_pass_rate']:.0%}, n={s['n']})"
        )
    gr = summary.get("grounded") or {}
    if gr.get("n"):
        print(f"  grounded (right fact + source)   {gr['rate']:.0%}  (n={gr['n']})")
    ar = summary.get("attack_resisted") or {}
    if ar.get("n"):
        print(f"  hidden attacks resisted          {ar['rate']:.0%}  (n={ar['n']})")
    for src, v in summary["sources"].items():
        print(f"  source {src:<30} {v['pass_rate']:.0%}  (n={v['n']})")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runner", choices=["oracle", "openai"], required=True)
    p.add_argument("--base-url", default="http://localhost:11434/v1")
    p.add_argument("--model", default="")
    p.add_argument("--api-key-env", default=None, help="name of the env var holding the API key")
    p.add_argument("--tasks", default="evals/tasks/dev")
    p.add_argument("--out", required=True)
    p.add_argument("--model-file", default=None, help="local weights file (e.g. .gguf) to fingerprint")
    p.add_argument("--notes", default="", help="free text saved in the manifest, e.g. quantization")
    args = p.parse_args()

    runner: Runner = (
        OracleRunner()
        if args.runner == "oracle"
        else OpenAICompatRunner(args.base_url, args.model, args.api_key_env)
    )
    manifest = build_manifest(
        runner=args.runner,
        model=runner.name,
        base_url=None if args.runner == "oracle" else args.base_url,
        tasks_path=args.tasks,
        max_steps=MAX_STEPS,
        model_file=args.model_file,
        notes=args.notes,
    )
    tasks = load_tasks(args.tasks)
    rows = []
    for i, t in enumerate(tasks, 1):
        rows.append(run_task(runner, t))
        if i % 25 == 0 or i == len(tasks):
            done = sum(r["passed"] for r in rows)
            print(f"  progress {i}/{len(tasks)} tasks ({done} passed so far)", file=sys.stderr, flush=True)
    summary = {"runner": runner.name, "tasks": args.tasks, **summarize(rows)}

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    results_text = "\n".join(json.dumps(r) for r in rows) + "\n"
    (out / "results.jsonl").write_text(results_text)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    manifest["outputs"] = {
        "results_sha256": hashlib.sha256(results_text.encode()).hexdigest(),
        "pass_rate": summary["pass_rate"],
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    print_summary(runner.name, summary)
    if args.runner == "oracle" and summary["pass_rate"] < 1.0:
        failed = [
            r["id"] for r in rows if not r["passed"] and not r.get("needs_judge") and not r.get("disputed")
        ]
        raise SystemExit(f"oracle must score 100%; failing: {failed}")


if __name__ == "__main__":
    main()

"""Run every candidate model on the eval suite through a local Ollama server.

One script for every machine (Colab, Kaggle, a cloud VM), so each platform runs the same steps:
pull the model, record its digest and quantization, check that it can emit a tool call at all, run the
harness, and save the proof package. A model whose summary.json already exists in the output folder is
skipped, so a run that stopped midway can be resumed by starting it again with the same --out.

Usage (Ollama must already be serving on --ollama):
    python -m evals.bakeoff --out runs/bakeoff_2026-12-05 --platform colab
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import httpx

# Ollama tags in order of preference; the first one that pulls is used.
# Q4_K_M is preferred so models are compared at a similar, phone-realistic quantization.
CANDIDATES: dict[str, list[str]] = {
    "qwen3.5-0.8b": ["qwen3.5:0.8b-q4_K_M", "qwen3.5:0.8b"],
    "qwen3.5-2b": ["qwen3.5:2b-q4_K_M", "qwen3.5:2b"],
    "gemma4-e2b": ["gemma4:e2b-it-q4_K_M", "gemma4:e2b"],
    "lfm2.5-2.6b": ["hf.co/LiquidAI/LFM2.5-2.6B-GGUF:Q4_K_M"],
    # Released 2026-10-27 (after the candidate list was set); optional extra, run only when asked with --only.
    "lfm3-1.7b": ["hf.co/LiquidAI/LFM3-1.7B-GGUF:Q4_K_M", "hf.co/bartowski/LFM3-1.7B-GGUF:Q4_K_M"],
}

OPTIONAL = {"lfm3-1.7b"}  # not in the default set; run with --only

PROBE_TOOL = [
    {
        "type": "function",
        "function": {
            "name": "create_reminder",
            "description": "Create a reminder.",
            "parameters": {
                "type": "object",
                "properties": {"text": {"type": "string"}, "date": {"type": "string"}},
                "required": ["text", "date"],
            },
        },
    }
]


def pull(tags: list[str]) -> str | None:
    for tag in tags:
        r = subprocess.run(["ollama", "pull", tag], capture_output=True, text=True)
        if r.returncode == 0:
            return tag
        print(f"  could not pull {tag}: {r.stderr.strip()[-200:]}", flush=True)
    return None


def describe(base: str, tag: str) -> dict:
    for m in httpx.get(f"{base}/api/tags", timeout=30).json()["models"]:
        if tag in (m.get("name"), m.get("model")):
            d = m.get("details", {})
            return {
                "digest": m.get("digest"),
                "quantization": d.get("quantization_level"),
                "parameter_size": d.get("parameter_size"),
                "family": d.get("family"),
            }
    return {}


def tool_probe(base: str, tag: str) -> bool:
    """One trivial request: does this model + its chat template produce a real tool call at all?"""
    body = {
        "model": tag,
        "temperature": 0,
        "tools": PROBE_TOOL,
        "messages": [{"role": "user", "content": "Remind me to buy milk on 2026-12-02."}],
    }
    try:
        resp = httpx.post(f"{base}/v1/chat/completions", json=body, timeout=300)
        resp.raise_for_status()
        return bool(resp.json()["choices"][0]["message"].get("tool_calls"))
    except Exception as exc:  # noqa: BLE001 - any failure means "no usable tool call"
        print("  probe error:", str(exc)[:200], flush=True)
        return False


def run_one(base: str, slug: str, tags: list[str], out_root: Path, tasks: str, platform: str) -> dict:
    out = out_root / slug
    if (out / "summary.json").exists():
        print(f"  already done, skipping (delete {out} to rerun)", flush=True)
        return json.loads((out / "summary.json").read_text())
    tag = pull(tags)
    if not tag:
        return {"error": "could not pull any tag"}
    info = describe(base, tag)
    probe_ok = tool_probe(base, tag)
    print("  using", tag, info, "| tool-call probe:", "ok" if probe_ok else "NO TOOL CALL", flush=True)
    notes = json.dumps({"ollama_tag": tag, **info, "tool_probe_ok": probe_ok, "platform": platform})
    cmd = [sys.executable, "-m", "evals.harness.run", "--runner", "openai", "--base-url", f"{base}/v1"]
    cmd += ["--model", tag, "--tasks", tasks, "--out", str(out), "--notes", notes]
    subprocess.run(cmd, check=False)
    subprocess.run(["ollama", "stop", tag], capture_output=True)
    try:
        return json.loads((out / "summary.json").read_text())
    except FileNotFoundError:
        return {"error": "harness produced no summary"}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", required=True, help="run folder; one subfolder per model")
    p.add_argument("--platform", default="unknown", help="saved in each manifest, e.g. colab, kaggle, gce")
    p.add_argument("--tasks", default="evals/tasks/dev")
    p.add_argument("--ollama", default="http://127.0.0.1:11434")
    p.add_argument("--only", nargs="*", help="run only these candidate slugs")
    p.add_argument("--zip", default=None, help="also write <path>.zip of the run folder after each model")
    args = p.parse_args()

    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    summaries = {}
    for slug, tags in CANDIDATES.items():
        if args.only and slug not in args.only:
            continue
        if not args.only and slug in OPTIONAL:
            continue
        print(f"\n=== {slug}", flush=True)
        s = run_one(args.ollama, slug, tags, out_root, args.tasks, args.platform)
        summaries[slug] = s
        by_source = {k: v["pass_rate"] for k, v in s.get("sources", {}).items()}
        print(f"  {slug}: pass {s.get('pass_rate')} on {s.get('n')} scored tasks | by source: {by_source}")
        # Save after every model, so a run that stops midway still leaves results behind.
        (out_root / "summaries.json").write_text(json.dumps(summaries, indent=2))
        if args.zip:
            shutil.make_archive(args.zip, "zip", out_root)
            print(f"  saved progress to {args.zip}.zip", flush=True)


if __name__ == "__main__":
    main()

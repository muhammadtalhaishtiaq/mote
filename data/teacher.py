"""Teacher pass: an open model rewrites each reference answer in natural words (runs on the GPU VM).

Only the final answer text is rewritten. The tool calls and tool results stay exactly as built by
data/trajectories.py, and data/assemble.py later keeps a rewrite only if Mote's scorer still passes it and it
cites
the same sources as the reference; otherwise the reference answer is used. The teacher is an Apache-2.0 model
(Qwen3.5-9B), so its outputs may be used to train Mote; it is named in the dataset card.

    python -m data.teacher --scenarios data/build/scenarios_clean.jsonl.gz --out <dir> [--limit 100]
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import gzip
import hashlib
import json
import subprocess
import time
from pathlib import Path

import httpx

TAGS = ["qwen3.5:9b", "hf.co/unsloth/Qwen3.5-9B-GGUF:UD-Q4_K_XL"]
PROMPT = """You are helping write example replies for a private phone assistant called Mote.

The user asked: {question}

A correct reply, written plainly:
{reference}

Rewrite that reply so it sounds natural and friendly, in 1 to 3 short sentences.
Rules:
- Keep every number, date, time, amount, code and name exactly as given.
- Keep every source tag in square brackets, such as [n123] or [f456], exactly as written,
  next to the fact it supports.
- Do not add any fact, advice or detail that is not in the reply above.
- If the reply says something could not be found, keep that meaning clearly.
Return only the rewritten reply."""


def read_jsonl(path: Path) -> list[dict]:
    raw = gzip.decompress(path.read_bytes()) if path.suffix == ".gz" else path.read_bytes()
    return [json.loads(x) for x in raw.decode().splitlines() if x.strip()]


def pull(base: str) -> tuple[str, str]:
    for tag in TAGS:
        if subprocess.run(["ollama", "pull", tag], capture_output=True).returncode == 0:
            info = httpx.post(f"{base}/api/show", json={"model": tag}, timeout=60).json()
            digest = next((m.get("digest", "") for m in httpx.get(f"{base}/api/tags").json()["models"]
                           if m["name"] == tag or m["model"] == tag), "")  # fmt: skip
            return tag, digest or info.get("details", {}).get("quantization_level", "")
    raise SystemExit("could not pull a teacher model")


def rewrite(base: str, tag: str, s: dict) -> dict:
    seed = int(hashlib.sha256(s["id"].encode()).hexdigest()[:8], 16)
    t0 = time.perf_counter()
    r = httpx.post(f"{base}/api/chat", timeout=300, json={
        "model": tag, "stream": False, "think": False,
        "options": {"temperature": 0.8, "seed": seed, "num_predict": 200},
        "messages": [{"role": "user", "content": PROMPT.format(question=s["message"], reference=s["reference"])}],  # noqa: E501
    })  # fmt: skip
    r.raise_for_status()
    text = (r.json().get("message") or {}).get("content", "").strip()
    return {"id": s["id"], "teacher_answer": text, "latency_s": round(time.perf_counter() - t0, 2)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--scenarios", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--limit", type=int, default=0, help="only the first N (pilot run)")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--ollama", default="http://127.0.0.1:11434")
    a = p.parse_args()

    rows = read_jsonl(Path(a.scenarios))
    rows = [
        s for s in rows if s["tags"][0] != "no_tool" and s.get("reference")
    ]  # arithmetic replies stay as written
    if a.limit:
        rows = rows[: a.limit]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dest = out / "teacher.jsonl"
    done = {json.loads(x)["id"] for x in dest.read_text().splitlines()} if dest.exists() else set()
    todo = [s for s in rows if s["id"] not in done]
    tag, digest = pull(a.ollama)
    meta = {
        "teacher": tag,
        "digest": digest,
        "scenarios": a.scenarios,
        "planned": len(rows),
        "temperature": 0.8,
    }
    (out / "teacher_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"teacher {tag} ({digest[:12]}): {len(todo)} to do, {len(done)} already done", flush=True)

    t0 = time.perf_counter()
    with dest.open("a") as f, cf.ThreadPoolExecutor(a.workers) as pool:
        futures = [pool.submit(rewrite, a.ollama, tag, s) for s in todo]
        for i, fut in enumerate(cf.as_completed(futures), 1):
            try:
                f.write(json.dumps(fut.result()) + "\n")
            except Exception as exc:  # a failed request falls back to the reference answer at assembly
                print(f"  error: {type(exc).__name__}: {exc}", flush=True)
            if i % 50 == 0 or i == len(todo):
                f.flush()
                rate = i / (time.perf_counter() - t0)
                print(f"  teacher progress {i}/{len(todo)} ({rate:.2f}/s)", flush=True)
    meta["seconds"] = round(time.perf_counter() - t0, 1)
    (out / "teacher_meta.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    main()

"""Write a short, phone-friendly PROGRESS.txt for a bake-off run.

Runs on the VM next to the results (vm_startup.sh calls it before every upload). Reads the run folder and
the VM log, and writes plain text: per-model progress, scores of finished models, elapsed time, a cost
estimate and the last log lines. Plain text opens directly in a phone browser from Cloud Storage.

    python3 progress.py <run_folder> <log_file> <started_epoch_s> <usd_per_hour>
"""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

MODELS = ["qwen3.5-0.8b", "qwen3.5-2b", "gemma4-e2b", "lfm2.5-2.6b"]


def bar(done: int, total: int, width: int = 20) -> str:
    filled = round(width * done / total) if total else 0
    return "#" * filled + "." * (width - filled)


def main() -> None:
    out, log, started, rate = Path(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
    lines = log.read_text(errors="replace").splitlines() if log.exists() else []

    # Which model is running, and how far: the log prints "=== <slug>" then "progress i/n tasks".
    current, progress = None, {}
    for line in lines:
        m = re.match(r"=== (\S+)$", line.strip())
        if m and m.group(1) in MODELS:
            current = m.group(1)
        p = re.search(r"progress (\d+)/(\d+) tasks", line)
        if p and current:
            progress[current] = (int(p.group(1)), int(p.group(2)))

    elapsed_h = max(0.0, time.time() - started) / 3600
    rows = []
    for slug in MODELS:
        summary = out / slug / "summary.json"
        if summary.exists():
            s = json.loads(summary.read_text())
            src = ", ".join(f"{k} {v['pass_rate']:.0%}" for k, v in s.get("sources", {}).items())
            rows.append(f"[done]    {slug:<13} pass {s['pass_rate']:.1%} of {s['n']}  ({src})")
        elif slug in progress:
            i, n = progress[slug]
            rows.append(f"[running] {slug:<13} {bar(i, n)} {i}/{n}")
        elif slug == current:
            rows.append(f"[running] {slug:<13} downloading / starting")
        else:
            rows.append(f"[waiting] {slug}")

    finished = any("=== finished:" in line for line in lines)
    text = "\n".join(
        [
            f"MOTE BAKE-OFF  {out.name}",
            f"updated   {time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())}",
            f"state     {'FINISHED (VM deleting itself)' if finished else 'running'}",
            f"elapsed   {elapsed_h:.2f} h",
            f"est. cost ${elapsed_h * rate:.2f} so far (~${rate:.2f}/h; Billing shows real charges later)",
            "",
            *rows,
            "",
            "last log lines:",
            *[f"  {x}" for x in [x for x in lines if x.strip()][-12:]],
            "",
        ]
    )
    (out / "PROGRESS.txt").write_text(text)


if __name__ == "__main__":
    main()

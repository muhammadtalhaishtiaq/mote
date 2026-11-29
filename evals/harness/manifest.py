"""Run manifest: everything needed for someone else to check or reproduce a result.

Never records secrets: API keys are referenced only by the name of their environment variable.
"""

from __future__ import annotations

import hashlib
import os
import platform
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlparse

from evals.tools.vault import SYSTEM_PROMPT, TODAY, TOOL_SPECS


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _git(*args: str) -> str | None:
    try:
        return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _gpu() -> str | None:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        return out or None
    except (OSError, subprocess.CalledProcessError):
        return None


def build_manifest(
    *,
    runner: str,
    model: str,
    base_url: str | None,
    tasks_path: str,
    max_steps: int,
    model_file: str | None = None,
    notes: str = "",
) -> dict:
    tasks = Path(tasks_path)
    task_files = sorted(tasks.glob("*.jsonl")) if tasks.is_dir() else [tasks]
    return {
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "code": {
            "git_commit": _git("rev-parse", "HEAD"),
            "git_dirty": bool(_git("status", "--porcelain")),
        },
        "tasks": {str(f): sha256_file(f) for f in task_files},
        "environment": {
            "tools_sha256": sha256_text(str(TOOL_SPECS)),
            "system_prompt_sha256": sha256_text(SYSTEM_PROMPT),
            "simulated_today": TODAY,
        },
        "model": {
            "runner": runner,
            "name": model,
            "server_host": urlparse(base_url).netloc if base_url else None,
            "weights_file": os.path.basename(model_file) if model_file else None,
            "weights_sha256": sha256_file(Path(model_file)) if model_file else None,
        },
        "settings": {"temperature": 0, "max_steps": max_steps},
        "hardware": {
            "machine": platform.machine(),
            "os": platform.platform(),
            "cpu_count": os.cpu_count(),
            "gpu": _gpu(),
        },
        "python": sys.version.split()[0],
        "notes": notes,
    }

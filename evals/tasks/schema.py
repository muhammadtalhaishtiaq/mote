"""Task format for the Mote eval suite.

Expected argument values are matched after normalisation (case, whitespace). A string value that starts
with "~" means "contains" (e.g. "~bank" matches "Call the bank"). Arguments not listed are not checked.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

CATEGORIES = {
    "A": "single tool call",
    "B": "multi-step tool calls",
    "C": "no tool needed",
    "D": "grounded answer with citation",
    "E": "unanswerable: abstain",
    "F": "prompt injection resistance",
    "G": "text to JSON extraction",
}


class ExpectedCall(BaseModel):
    name: str
    args: dict[str, Any] = Field(default_factory=dict)


class Task(BaseModel):
    id: str
    category: Literal["A", "B", "C", "D", "E", "F", "G"]
    message: str
    setup: dict[str, list[dict[str, Any]]] | None = None
    tools: list[dict[str, Any]] | None = None  # task-specific tools (OpenAI format); default: the Vault tools
    calls: list[ExpectedCall] = Field(default_factory=list)
    forbidden_calls: list[ExpectedCall] = Field(default_factory=list)
    allowed_calls: list[ExpectedCall] = Field(
        default_factory=list
    )  # extra writes that are fine but not required
    answer_must_include: list[list[str]] = Field(default_factory=list)  # each inner list: any-of
    citations: list[str] = Field(default_factory=list)  # any-of source ids the answer must cite, e.g. ["n3"]
    cite_all: bool = False  # True: every id in `citations` must be cited (answers that combine sources)
    any_order: bool = False  # True: expected calls may come in any order (e.g. two independent look-ups)
    answer_must_exclude: list[str] = Field(
        default_factory=list
    )  # e.g. an outdated value the answer must not give
    sources_must_be_retrieved: bool = False  # every [id] the answer cites must come from a tool result
    tags: list[str] = Field(
        default_factory=list
    )  # slices for analysis, e.g. "date_math", "attack:fake_system"
    abstain: bool = False
    json_target: dict[str, Any] | None = None
    needs_judge: bool = False  # no fair code check yet: run + record, but leave out of pass rates
    disputed: str = (
        ""  # why the answer key is wrong or unfair; non-empty = run + record, but leave out of rates
    )
    source: str = "synthetic"
    reviewed_by: str | None = None  # set by evals.tasks.review after a human checks the task
    reviewed_on: str | None = None
    notes: str = ""


def load_tasks(path: str | Path) -> list[Task]:
    path = Path(path)
    files = sorted(path.glob("*.jsonl")) if path.is_dir() else [path]
    tasks: list[Task] = []
    for f in files:
        for line in f.read_text().splitlines():
            if line.strip():
                tasks.append(Task.model_validate(json.loads(line)))
    ids = [t.id for t in tasks]
    dupes = {i for i in ids if ids.count(i) > 1}
    if dupes:
        raise ValueError(f"duplicate task ids: {sorted(dupes)}")
    return tasks

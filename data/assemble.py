"""Assemble the SFT dataset: conversations + final answers, each one re-checked by Mote's scorer.

For every clean scenario the final answer is the teacher's rewrite when it (1) passes Mote's scorer for that
scenario and (2) cites exactly the same source ids as the reference; otherwise the reference answer is
used. Every
row records which one it got (`answer_source`), the weakness it trains, and its family.

    python -m data.assemble --scenarios data/build/scenarios_clean.jsonl.gz --teacher <run>/teacher.jsonl \
        --out data/build/sft_v1.jsonl.gz
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from data.teacher import read_jsonl
from data.trajectories import build, check
from evals.tools.vault import TOOL_SPECS

ID = re.compile(r"\[([a-z]\d{1,3})\]")
MAX_CHARS = 600


# Stock openers and sign-offs the teacher adds ("Hey!", "Let me know if you need anything else!"). They carry
# no information, and a fifth of rewrites had one, so Mote would learn to pad every reply. Removed before
# checking.
OPENER = re.compile(r"^(hey( there)?|hi( there)?|sure|of course|great question)[!,.]\s+", re.I)
SIGNOFF = re.compile(
    r"\s*(let me know[^.!?]*|feel free to[^.!?]*|hope (this|that) helps[^.!?]*"
    r"|is there anything else[^.!?]*)[.!?]*\s*$",
    re.I,
)
# v1.1 (2026-12-25): the smoke-trained model copied filler endings ("Hope you have a great trip!",
# "That's all I have for you!", "I'll make sure to remind you then."). Only a whole last sentence without a
# source id is removed.
FILLER = re.compile(
    r"(?:^|(?<=[.!?]))\s*(hope you[^.!?\[]*|have an? (great|safe|wonderful|good|nice|fun|lovely)[^.!?\[]*"
    r"|enjoy (your|the)[^.!?\[]*|that'?s all i have[^.!?\[]*|that gives you plenty of time[^.!?\[]*"
    r"|that'?s coming up soon|i'?ll make sure to remind you[^.!?\[]*)[.!?]*\s*$",
    re.I,
)
EMOJI_END = re.compile(r"\s*[\U0001F300-\U0001FAFF\u2600-\u27BF]+\s*$")


def tidy(text: str) -> str:
    text = OPENER.sub("", text.strip())
    for _ in range(2):
        text = EMOJI_END.sub("", text)
        text = SIGNOFF.sub("", text).strip()
        text = FILLER.sub("", text).strip()
    return text[:1].upper() + text[1:] if text else text


def choose(s: dict, teacher: str | None) -> tuple[str, str, str]:
    """(answer, source, reason the teacher answer was rejected or '')."""
    teacher = tidy(teacher) if teacher else teacher
    if not teacher:
        return s["reference"], "template", "no teacher answer"
    if len(teacher) > MAX_CHARS:
        return s["reference"], "template", "too long"
    if set(ID.findall(teacher)) != set(ID.findall(s["reference"])):
        return s["reference"], "template", "different sources"
    res = check(s, teacher)
    if not res["passed"]:
        failed = ",".join(k for k, v in res["checks"].items() if not v)
        return s["reference"], "template", f"scorer: {failed}"
    return teacher, "teacher", ""


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--scenarios", required=True)
    p.add_argument("--teacher", default=None, help="teacher.jsonl from the teacher run (optional)")
    p.add_argument("--teacher-name", default="unknown")
    p.add_argument("--out", required=True)
    a = p.parse_args()

    teach = {r["id"]: r["teacher_answer"] for r in read_jsonl(Path(a.teacher))} if a.teacher else {}
    rows, stats, reasons = [], Counter(), Counter()
    for s in read_jsonl(Path(a.scenarios)):
        msgs, _ = build(s)
        answer, src, why = choose(s, teach.get(s["id"]))
        if why and s["id"] in teach:
            reasons[why.split(":")[0]] += 1
        stats[(s["tags"][0], src)] += 1
        rows.append({
            "id": s["id"], "family": s["tags"][0], "weakness": s["weakness"],
            "answer_source": src if src == "template" else f"teacher:{a.teacher_name}",
            "messages": msgs + [{"role": "assistant", "content": answer}], "tools": TOOL_SPECS,
        })  # fmt: skip
    text = "".join(json.dumps(r) + "\n" for r in rows)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(gzip.compress(text.encode(), mtime=0) if out.suffix == ".gz" else text.encode())
    summary = {
        "rows": len(rows),
        "sha256_uncompressed": hashlib.sha256(text.encode()).hexdigest(),
        "by_family": {f"{k[0]}/{k[1]}": v for k, v in sorted(stats.items())},
        "teacher_answers_received": len(teach),
        "teacher_answers_kept": sum(v for k, v in stats.items() if k[1] == "teacher"),
        "teacher_rejected_by_reason": dict(reasons),
    }
    stem = out.name.removesuffix(".gz").removesuffix(".jsonl")
    out.with_name(stem + "_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

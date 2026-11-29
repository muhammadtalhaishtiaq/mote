# ADR 0001 — Build the evaluation suite before choosing or training a model

- Status: accepted
- Date: 2026-11-29

## Context
Current small open models (Qwen3.5, Gemma 4 E2B, LFM2.5) already ship with tool calling. Fine-tuning only makes
sense if we can show, with numbers, where a base model falls short on the job Mote is for, and whether training
fixed it.

## Decision
- Build a simulated phone (nine tools, fake data) and a task suite first, scored by code wherever possible.
- Choose the base model by a bake-off on that suite (accuracy, latency, memory), not by public leaderboards.
- Only target weaknesses that matter on a phone and that post-training can change (behaviour, format, tool
  choice, refusal), not raw knowledge.

## Consequences
- Every claim in the model card maps to a script in `evals/`.
- The oracle runner must always score 100%; it guards the scorers against bugs.
- An LLM judge is used only where wording matters, and reported separately from code-scored checks.

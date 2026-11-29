# ADR 0002 — Keep the final-exam split private until release

- Status: accepted
- Date: 2026-11-29

## Context
If held-out test tasks are public, they can end up in training data (ours or anyone's), and scores on them stop
meaning anything.

## Decision
- Tasks are split into `dev` (public, used while building) and `final` (held out).
- `evals/tasks/final/` is git-ignored and stored privately until the model is released.
- When the final split is frozen, its SHA-256 hash is committed. At release the file is published so anyone can
  check it matches the hash, i.e. it was not edited after seeing results.
- No training data may be generated from, or filtered using, final-split tasks.

## Consequences
- Final-exam numbers are reported only at gate time (step 5), not during development.

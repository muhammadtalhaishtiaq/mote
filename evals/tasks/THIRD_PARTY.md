# Third-party task data

## Berkeley Function Calling Leaderboard (BFCL) v4

- File: `evals/tasks/dev/bfcl_live_v4.jsonl` (100 tasks)
- Source: https://github.com/ShishirPatil/gorilla, `berkeley-function-call-leaderboard/bfcl_eval/data/`,
  commit `6ea5797`
- License: Apache License 2.0 (same license as this repository; see `LICENSE`). Copyright the Gorilla / BFCL authors.
- What was taken: a seeded random subset (seed 7) of 60 `live_simple` tasks and 40 `live_irrelevance` tasks. The
  "live" sets are built from requests contributed by real users.
- Changes made by `evals/tasks/import_bfcl.py`:
  - converted to Mote's task format; each task's `source` names the original BFCL id and commit
  - function names made API-safe (`.` replaced with `_`); BFCL type names mapped to JSON Schema
  - only single-message requests whose answers use plain (scalar) argument values were eligible
  - `live_simple` -> category A (one correct call); `live_irrelevance` -> category C (no provided tool fits)
  - BFCL's "" in an answer list means the argument may be omitted; our scorer follows that convention

Caveats: BFCL has been public since 2024, so models may have seen it during training, and an independent audit in
2026 reported defects in a sample of BFCL v4 tasks. Scores on this subset are reported separately from Mote's own
tasks and are one signal, not the main result.

# Private final exam (held out)

The final exam is kept private until Mote is released (docs/adr/0002). Only its fingerprint is public, so anyone can
check at release time that it was not changed after results were seen.

| Split | Tasks | SHA-256 of the file | Made by | Frozen |
|---|---|---|---|---|
| `final/generated_final_v1.1.jsonl` (current) | 118 (66 D, 35 F, 10 B, 7 E); 116 scored, 2 disputed | `40489d8a822ca03588d07e0888839ba7f3e01f8f7de901f4c5058adddf0c69c1` | `evals/tasks/generate.py` at the suite v0.7.1 commit, same secret seed, `--prefix FX --scale 0.7` | 2026-12-06 |
| `final/generated_final_v1.jsonl` (superseded, never run) | 118 | `72cd5eb74eae6388178f791ba80a76b7ff532e3466184a05136caeeb674e5a08` | `evals/tasks/generate.py` at commit `345cb33`, secret seed, `--prefix FX --scale 0.7` | 2026-12-05 |

Why v1.1: the first model run on the public generated tasks (suite v0.7) showed three grading flaws in the templates
(see docs/EVALUATION.md, suite v0.7.1). The same seed was regenerated with the fixed templates: every question, every
piece of data and every expected answer is unchanged; only grading rules changed (call order no longer required for
two independent look-ups; mentioning the outdated or near-miss value is no longer a fail by itself; texting someone
who is not in the contacts is marked disputed). No model had been run on the final exam before this change.

- Same task families as the public generated tasks, with different invented values, so it measures whether trained
  behaviour carries over to unseen data rather than memorised answers. The answer key scores 100% on it and no task
  duplicates a public one.
- The seed and the file are published at release; regenerating with that seed at the commit named above must give a file
  with the matching hash.
- It is run once, at the release gate (step 5). Training data is never generated from it or filtered with it.
- Planned addition before the gate: hand-written final tasks that do not come from these templates.

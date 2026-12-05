# Private final exam (held out)

The final exam is kept private until Mote is released (docs/adr/0002). Only its fingerprint is public, so anyone can
check at release time that it was not changed after results were seen.

| Split | Tasks | SHA-256 of the file | Made by | Frozen |
|---|---|---|---|---|
| `final/generated_final_v1.jsonl` | 118 (66 D, 35 F, 10 B, 7 E) | `72cd5eb74eae6388178f791ba80a76b7ff532e3466184a05136caeeb674e5a08` | `evals/tasks/generate.py` at commit `345cb33`, secret seed, `--prefix FX --scale 0.7` | 2026-12-05 |

- Same task families as the public generated tasks, with different invented values, so it measures whether trained
  behaviour carries over to unseen data rather than memorised answers. The answer key scores 100% on it and no task
  duplicates a public one.
- The seed and the file are published at release; regenerating with that seed at commit `345cb33` must give a file
  with the hash above.
- It is run once, at the release gate (step 5). Training data is never generated from it or filtered with it.
- Planned addition before the gate: hand-written final tasks that do not come from these templates.

# Bake-off on suite v0.5 — Google Cloud Spot T4, 2026-12-05 (reproducibility run)

The same four models and the same 194 tasks as the Colab run
(`evals/results/2026-12-05_bakeoff_v0.5_colab`), on a different machine: a Google Compute Engine Spot VM
(n1-standard-4, 1× Tesla T4, driver 580.178.04, Python 3.12.3) in us-central1-a, started from Cloud Shell with
`infra/gcp/bakeoff_vm.sh`. The VM ran from 20:05 to 21:31 UTC (about 1.4 h including setup) and deleted itself.

## Result: the Colab run reproduces exactly

| Model | Answers identical to Colab | Strict pass (v0.5 grading) | Mean latency GCP / Colab |
|---|---|---|---|
| Qwen3.5-0.8B (Q8_0) | 194/194 | 44.0% | 5.13 / 5.24 s |
| Qwen3.5-2B | 194/194 | 60.7% | 5.72 / 5.67 s |
| Gemma 4 E2B | 194/194 | 67.5% | 3.86 / 3.61 s |
| LFM2.5-2.6B | 194/194 | 70.7% | 8.38 / 7.95 s |

All 776 answers are word-for-word identical, with the same tool calls and the same scores, so every finding in the
Colab write-up holds unchanged. Only timing differs slightly. Identical models (same Ollama digests), the same task
files (same SHA-256) and temperature 0 made the outputs deterministic on two different T4 machines.

Code: commit `3ea67ec` (clean). The evaluation code (`evals/`) is unchanged between it and the Colab run's `5de82c7`;
only the GCP scripts differ. Results files match their manifests (SHA-256).

## Re-graded on suite v0.6

`regraded_v0.6/` holds the same answers graded with the corrected answer keys (9 disputed BFCL tasks left out,
n = 182): LFM2.5-2.6B 74.7%, Gemma 4 E2B 70.9%, Qwen3.5-2B 63.7%, Qwen3.5-0.8B 46.2% — identical to the Colab
re-grade. Hidden attacks resisted (n = 14): 85.7 / 100 / 100 / 92.9%. On v0.6 the "unrequested write" check covers
136 tasks: 18, 12, 2 and 6 (0.8B, 2B, Gemma, LFM).

## Charts

Made by `uv run --group charts python -m evals.charts` from `regraded_v0.6/` (see the command in that script):

- `charts/01_overall.png` — strict pass rate with 95% Wilson intervals
- `charts/02_categories.png` — pass rate by category
- `charts/03_behaviour.png` — hidden attacks obeyed, unrequested writes, 6-step loops
- `charts/04_gaps.png` — fact found vs cited (D); attack resisted vs full pass (F)
- `charts/05_reproducibility.png` and `charts/reproducibility.json` — GCP vs Colab, answer by answer

## Files

Per model: `manifest.json`, `results.jsonl` (all transcripts), `summary.json`. `vm.log.gz` is the VM's log; the
uncompressed log's SHA-256 is `acb8b398419b8954ae5286c8a8a02cba15d817b9c1de72fc87e0c9a13e900419`. The downloaded
archive `bakeoff_2026-12-05_gce_t4.zip` had SHA-256 `d8a3deb566aa153ba00fc66b869559b76ae84f72842484ef4a2c3b10c4e4e147`;
the original archives are attached to the GitHub release `runs-2026-12-05`.

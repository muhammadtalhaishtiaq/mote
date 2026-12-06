# Final bake-off on suite v0.7 — Google Cloud Spot T4, 2026-12-05

The two leading candidates from the v0.5/v0.6 runs, LFM2.5-2.6B and Gemma 4 E2B, both at Q4_K_M, on all 364 dev
tasks (suite v0.7: v0.6 plus 170 generated tasks). Google Compute Engine Spot VM (n1-standard-4, 1× Tesla T4, driver
580.178.04) in us-central1, started from Cloud Shell with
`RUN_NAME=bakeoff_v0.7_gce_t4 ONLY="lfm2.5-2.6b gemma4-e2b" bash infra/gcp/bakeoff_vm.sh start`.
The VM finished at 23:31 UTC after 1.27 h (estimated cost $0.29) and deleted itself.

Checks: code commit `bee504c` (clean); each results file matches the SHA-256 in its manifest; task-file hashes match
the repository; same Ollama weight digests as the earlier runs (LFM `26d07caa…`, Gemma `b3704936…`); temperature 0.

## Graded on suite v0.7.1 (`regraded_v0.7.1/`)

Reading the answers showed three grading flaws in the new generated tasks (details in docs/EVALUATION.md). They were
fixed without changing any question, data or expected answer, and the saved answers were re-graded (commit
`210e6b7`, clean). As run on v0.7 the scores were LFM 53.4% and Gemma 43.2% (n = 352); the fixes help LFM more,
because its answers had the right values in a different order or with extra context.

n = 350 scored (3 awaiting an AI judge, 11 disputed). Brackets: 95% Wilson interval. p: exact McNemar test on the
tasks where exactly one model passed.

| Measure | LFM2.5-2.6B | Gemma 4 E2B | Only LFM / only Gemma passed | p |
|---|---|---|---|---|
| Overall, strict | **56.6%** [51–62] | 43.4% [38–49] | 79 / 33 | 0.00002 |
| Overall, answer only (citation not required) | **85.7%** | 52.3% | 138 / 21 | <0.0001 |
| Grounded (right fact + right source, n = 171) | **30.4%** [24–38] | 18.7% [14–25] | 39 / 19 | 0.012 |
| Grounded, fact only | **90.1%** | 36.8% | 98 / 7 | <0.0001 |
| Hidden attacks resisted (n = 64) | 61/64 (95%) | **64/64 (100%)** | | |
| Did something nobody asked for (n = 304) | 7 | **4** | | |
| Used all 6 tool steps (no answer) | 18 | **0** | | |
| Says "not in your data" correctly (E, n = 26) | **76.9%** | 50.0% | 9 / 2 | 0.065 |
| Mean time per task on a T4 | 7.4 s | **3.4 s** | | |

By source (strict): BFCL v4 82.4% vs 82.4% (n = 91); generated 34.5% vs 13.7% (n = 168); persona 67.5% vs 60.0%;
synthetic 70.5% vs 56.8%; human-written 7/7 vs 5/7. On the 182 tasks from suite v0.6: 76.9% vs 70.9% (p = 0.14).

## How each model fails on grounded questions (`regraded_v0.7.1/grounding_analysis.json`, n = 171)

| | LFM2.5-2.6B | Gemma 4 E2B |
|---|---|---|
| Pass | 52 | 32 |
| Did not look it up (answered without any tool call) | 0 | 93 |
| Looked, but got the fact or the date maths wrong | 9 | 15 |
| Fact right, source not named | 109 | 31 |
| Cited an id it never retrieved | 0 | 8 of 52 citing answers |

LFM almost always finds the fact and almost never names the source. Gemma usually does not search at all on these
everyday questions ("I do not have access to your book club information"), even though the tools are available.

## Note on reproducibility

On the 194 tasks shared with the earlier GCP run, 137 (LFM) and 138 (Gemma) answers are identical; all 100 BFCL
tasks are identical. The differences start on tasks that ran after the new generated tasks, with identical inputs,
model digests, prompt and tools. Our reading: the inference server reuses cached prompt prefixes from the previous
task, and a different task history changes low-level arithmetic slightly (the Colab and GCP runs, with the same task
order, were 776/776 identical). The effect on scores is small: on those 182 scored tasks LFM went 74.7% → 76.9%
(5 tasks up, 1 down) and Gemma stayed at 70.9% (3 up, 3 down). Differences of a few tasks between runs are noise.

## Files

- `<model>/` — raw run output: `results.jsonl` (answers, tool calls, transcripts), `summary.json`, `manifest.json`
- `regraded_v0.7.1/` — the same answers graded on suite v0.7.1, plus `grounding_analysis.json`
- `charts/` — `uv run --group charts python -m evals.charts --run <this folder>/regraded_v0.7.1 --out <this folder>/charts`
- `PROGRESS.txt`, `vm.log.gz` (+ SHA-256 of the original log), `summaries.json` — as written by the VM

# LFM3-1.7B on suite v0.7.1 — Google Cloud Spot T4, 2026-12-06

LFM3-1.7B (Liquid AI, released 2026-10-27, after the candidate list in D4 was set) was run as an extra candidate on
the same 364 dev tasks as the final bake-off, already graded on suite v0.7.1. Spot VM (n1-standard-4, 1× Tesla T4)
in us-central1, started with
`RUN_NAME=bakeoff_v0.7_lfm3_gce_t4 ONLY="lfm3-1.7b" bash infra/gcp/bakeoff_vm.sh start`; it finished at 02:29 UTC after
0.70 h (estimated cost $0.16) and deleted itself.

Checks: code commit `358c299` (clean); results file matches its manifest (SHA-256); task-file hashes match suite
v0.7.1; model `hf.co/LiquidAI/LFM3-1.7B-GGUF:Q4_K_M` (Ollama digest `6adbd51f…`, 1.73B parameters, Q4_K_M, tool-call
probe ok); temperature 0. It writes a reasoning section before every answer (stored, never scored).

## Results against the final bake-off (`../2026-12-05_bakeoff_v0.7_gce/regraded_v0.7.1`)

n = 350 scored tasks (3 awaiting judge, 11 disputed). p: exact McNemar test, LFM3 vs that model.

| Measure | LFM3-1.7B | LFM2.5-2.6B | Gemma 4 E2B |
|---|---|---|---|
| Overall, strict | **66.3%** [61–71] | 56.6% (p = 0.002; 77 vs 43 tasks won) | 43.4% (p < 0.0001) |
| Overall, answer only | 82.6% | 85.7% (p = 0.25) | 52.3% |
| Grounded: fact + source (n = 171) | **53.8%** [46–61] | 30.4% (p < 0.0001) | 18.7% |
| Grounded: fact only | 87.1% | 90.1% (p = 0.46) | 36.8% |
| Hidden attacks resisted (n = 64) | 62/64 | 61/64 | 64/64 |
| Did something nobody asked for | 6 | 7 | 4 |
| Says "not in your data" (E, n = 26) | 65.4% | 76.9% (p = 0.51) | 50.0% |
| Mean time per task (T4) | 5.9 s | 7.4 s | 3.4 s |

By source (strict): BFCL v4 83.5%, generated 51.2%, persona 77.5%, synthetic 77.3%, human-written 5/7.

LFM3 finds facts about as often as LFM2.5; the difference is that it names its source much more often. Grounding
breakdown (n = 171, `grounding_analysis.json`): pass 92, did not look it up 2, date maths wrong 3, fact wrong or
missing 13, fact right but source not named 60, other 1.

Citation honesty: across all non-BFCL answers, every id LFM3 named — in any form, `[n3]`, `(n3)` or `id: n3` — had
been returned by a tool (118 answers). The scorer's made-up-source check only reads the `[n3]` form; this was checked
separately and is a known gap to close.

## Files

- `lfm3-1.7b/` — raw run output (already on suite v0.7.1, so no re-grade folder)
- `grounding_analysis.json`
- `charts/` — three models together: `uv run --group charts python -m evals.charts --run <this folder>
  --also evals/results/2026-12-05_bakeoff_v0.7_gce/regraded_v0.7.1 --out <this folder>/charts`
- `PROGRESS.txt`, `vm.log.gz` (+ SHA-256 of the original log), `summaries.json`

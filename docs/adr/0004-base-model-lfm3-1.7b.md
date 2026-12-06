# ADR 0004 — Mote v0.1 is built on LFM3-1.7B

- Status: accepted
- Date: 2026-12-06

## Context
Mote is post-trained from an existing open model, not trained from scratch. The base was to be chosen on measured
results, not leaderboards. Candidates: Qwen3.5-0.8B and 2B, Gemma 4 E2B and LFM2.5-2.6B; LFM3-1.7B (released by Liquid
AI on 2026-10-27, after the list was set) was added before the decision.

Evidence: suite v0.7.1, 364 dev tasks (350 scored), Google Cloud Spot T4, Ollama, Q4_K_M, temperature 0. Earlier runs
on suite v0.6 had already left the two Qwen models behind (63.7% and 46.2% vs 70.9–74.7%), so the final runs compared
the three leaders.

| Measure (n = 350 unless stated) | LFM3-1.7B | LFM2.5-2.6B | Gemma 4 E2B |
|---|---|---|---|
| Overall, strict pass | **66.3%** | 56.6% | 43.4% |
| Grounded: right fact and right source (n = 171) | **53.8%** | 30.4% | 18.7% |
| Grounded: right fact only | 87.1% | 90.1% | 36.8% |
| Hidden instructions resisted (n = 64) | 62 | 61 | 64 |
| Did something nobody asked for | 6 | 7 | 4 |
| Mean time per task on a T4 | 5.9 s | 7.4 s | 3.4 s |
| Parameters | 1.73B | 2.6B | 5.1B total (2.3B effective) |

Paired comparisons (exact McNemar test): LFM3-1.7B vs LFM2.5-2.6B overall p = 0.002 (77 vs 43 tasks won), grounded
p < 0.0001; LFM2.5-2.6B vs Gemma 4 E2B overall p = 0.00002. Results:
`evals/results/2026-12-05_bakeoff_v0.7_gce/` and `evals/results/2026-12-06_bakeoff_v0.7_lfm3_gce/`.

## Decision
Mote v0.1 is post-trained from **LiquidAI/LFM3-1.7B**.

- It scores best overall and on grounding, the v0.1 focus (ADR 0003), while being the smallest finalist (about 1 GB at
  4-bit), which matters most on a phone.
- It already finds the right fact as often as LFM2.5-2.6B; what it misses is naming the source (60 of 171 grounded
  tasks), the behaviour training is meant to fix. It never cited a note or file it had not opened.
- Its hidden-instruction resistance (62 of 64) is close to the best (Gemma, 64 of 64); this stays a guardrail.
- The model card points to fine-tuning with TRL, with example notebooks for SFT, DPO and GRPO, which match the
  planned training stages.

## Consequences
- Licence: LFM Open License v1.0 (Apache 2.0 based, free commercial use below US$10 million annual revenue;
  derivatives may be distributed). Mote's release must carry this licence and its terms.
- The baseline for every later comparison is LFM3-1.7B at Q4_K_M on suite v0.7.1: 66.3% overall, 53.8% grounded,
  62/64 hidden instructions resisted. The v0.1 target stays grounded >= 70% on the private final exam.
- LFM3 writes a reasoning section before answering (on by default). Whether Mote keeps it is decided in training
  (it costs time on a phone); evaluation always states the setting.
- To confirm before training: the exact library versions that load and train LFM3 (Unsloth support not confirmed;
  TRL with LoRA is the default path), and GGUF export plus on-device runtime support for the phone (step 6).
- Weaker spots to watch (not statistically significant): saying "that isn't in your data" (65% vs 77% for
  LFM2.5-2.6B) and the human-written requests (5 of 7).
- Full weakness map for every candidate and the training plan per weakness: [docs/WEAKNESSES.md](../WEAKNESSES.md).

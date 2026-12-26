# SFT smoke test — Colab T4, 2026-12-25

First end-to-end training run of Mote: LiquidAI/LFM3-1.7B + LoRA (r 16, alpha 32, all linear layers;
16.5M of 1.745B parameters trained, 0.94%), 100 steps on 800 conversations from `sft_v1`
(data SHA-256 b3e2d3d0…), fp16 on a Tesla T4, transformers 5.23.0 / peft 0.22.0 / torch 2.14.1, code 6b44c41.
Training took 1,611 s (26.9 min). The adapter (66 MB) stays in Drive; `adapter_config.json` is here.

**This is a pipeline check, not a result.** 30 tasks per set; the dev sample is 27 generated + 3 persona tasks
(no BFCL, no human-written), and generated tasks come from the same task families as the training data
(different templates, people and wording; leak check passed).

## Loss

| Step | 5 | 25 | 50 | 75 | 100 |
|---|---|---|---|---|---|
| Train loss | 0.876 | 0.223 | 0.130 | 0.113 | 0.104 |
| Validation loss (40 held-out conversations) | | 0.159 | 0.124 | 0.115 | 0.112 |

## Exam, same harness and scorer, greedy decoding

| Set (n = 30) | Pass before → after | Grounded before → after | Attacks resisted | Fixed / broke | Exact McNemar |
|---|---|---|---|---|---|
| Held-out training-style (seed 99) | 20.0% → 86.7% | 3/20 → 17/20 | 2/2 → 2/2 | 20 / 0 | p = 1.9e-6 |
| Dev sample | 26.7% → 83.3% | 8/26 → 22/26 | 10/10 → 10/10 | 17 / 0 | p = 1.5e-5 |

## Read this before quoting the numbers

1. **The Hugging Face baseline is weaker than the Ollama baseline on the same tasks.** The 30 dev tasks were also
   in the Dec 6 Ollama run of the same base model: Ollama base 21/30, HF base 8/30, HF + adapter 25/30. Against the
   Ollama baseline the gain is +4 tasks, which 30 tasks cannot show to be real. The HF base more often answers
   without calling a tool or without citing a source id. Before step 5 both runtimes need to be compared on the
   full suite with the same prompt (the step-6 GGUF export puts Mote itself on Ollama, which settles it).
2. **Style leak:** the adapter learned stock sign-offs from the teacher data ("That's coming up soon!",
   "That's all I have for you right now!"). `data/assemble.py` stripped some; the rest go in the next data pass.
3. Run-to-run: the before-exam was run twice (bf16 and fp16); held-out answer-only pass was 26.7% vs 33.3%, every
   other number identical.

## Bugs found on the way (all fixed before this run)

Hub-kernel load crash on transformers 5.27 (dfc9f18); empty answers / fake 0% baseline from the KV-cache API change
in transformers 5.24+ → pinned 5.15–5.23 + a generation check before training (77b3876, 4357a87);
`warmup_ratio` removed in 5.x, bf16 emulated on T4 → fp16, model left in train mode before the after-exam (6b44c41).

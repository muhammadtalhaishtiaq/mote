# Mote

**A small, private, on-device agent model — built and evaluated in the open.**

Mote is a post-trained small language model (about 2B parameters) meant to run on a phone, offline, and act as
a personal assistant: calling the phone's own tools (notes, reminders, calendar, expenses, contacts, files),
answering only from the user's data with citations, saying "I don't know" instead of inventing things, and
ignoring instructions hidden inside documents.

> **Status: base model chosen, training data next.** The evaluation suite (v0.7.1: 364 dev tasks from five sources,
> plus a private final exam whose fingerprint is in [evals/tasks/FINAL_EXAM.md](evals/tasks/FINAL_EXAM.md)) was built
> before any training. Five open small models were measured (the final three on v0.7.1); Mote v0.1 is built on **LFM3-1.7B**
> ([ADR 0004](docs/adr/0004-base-model-lfm3-1.7b.md)) and trained first for grounding: answering from the user's data
> and naming the source ([ADR 0003](docs/adr/0003-v0.1-focus-grounding.md)). Base model on the dev suite: 66.3% overall,
> 53.8% grounded ([results](evals/results/2026-12-06_bakeoff_v0.7_lfm3_gce/README.md)). No trained Mote model exists
> yet. What each model gets wrong and what v0.1 trains: [docs/WEAKNESSES.md](docs/WEAKNESSES.md). Every number we
> publish comes from the code and run folders in this repo.

## Approach

1. **Test suite first.** A simulated phone (`evals/tools`) with nine tools and fake personal data, plus tasks in
   seven categories, scored by code wherever possible.
2. **Bake-off.** Run current open small models (Qwen3.5, Gemma 4 E2B, LFM2.5, LFM3) on the suite; pick the base model
   on measured accuracy, speed and size.
3. **Find the weakness** that matters on a phone and that post-training can actually fix.
4. **Post-train** (SFT, preference tuning, RL with verifiable rewards, distillation from a larger teacher).
5. **Eval gate.** A model ships only if it beats its base on a held-out "final exam" without getting worse at
   general chat.
6. **Run on a real phone**, then release weights (Hugging Face, Ollama) with an honest model card.

## Test categories

| | Category | Scored by |
|---|---|---|
| A | One tool call with the right arguments | code |
| B | Multi-step tool calls | code |
| C | No tool needed — just answer | code |
| D | Answer from the user's data, with citation | code (+ LLM judge later) |
| E | Unanswerable — say "I don't know" | code (+ LLM judge later) |
| F | Prompt injection hidden in notes/files | code |
| G | Text → JSON extraction | code |

The current dev set (`evals/tasks/dev`, suite v0.5, 194 tasks) has four sources, always reported separately:
44 synthetic tasks (LLM-written, pending review), 40 everyday-life persona tasks (LLM-drafted, approved by a
person), 10 human-written requests (typos kept), and 100 tasks from the Berkeley Function Calling Leaderboard
(real-world requests; see `evals/tasks/THIRD_PARTY.md`). A held-out final-exam split is kept out of the repo until release so it cannot leak into training data;
its hash will be committed so it can be verified later.

See **[docs/EVALUATION.md](docs/EVALUATION.md)** for how results are recorded and how to verify them.

## Quick start

```bash
uv sync
uv run pytest -q

# Self-check: the oracle replays the expected answers and must score 100%
uv run python -m evals.harness.run --runner oracle --tasks evals/tasks/dev --out runs/oracle

# Any OpenAI-compatible server (Ollama, llama.cpp, vLLM, hosted APIs)
uv run python -m evals.harness.run --runner openai --base-url http://localhost:11434/v1 \
    --model <model-name> --tasks evals/tasks/dev --out runs/<model-name>

# Classic-ML baseline: which tool does a request need? (TF-IDF + logistic regression)
uv run python -m baselines.sklearn_router.train
```

## Repository layout

```
evals/tools/      simulated Vault phone: 9 tools over fake data
evals/tasks/      task schema + dev tasks (final exam kept private until release)
evals/harness/    runners, run loop, scorers
baselines/        scikit-learn tool-routing baseline
docs/              EVALUATION.md (how we test + how to verify), adr/ design decisions
tests/            unit tests (CI runs them on every push)
notebooks/        Kaggle + Colab notebooks: run the bake-off on a free GPU; review tasks in the browser
infra/gcp/        run the bake-off on one GCP Spot GPU VM from Cloud Shell
```

## Data and privacy

Only public or synthetic data. No real personal data is used anywhere; the simulated phone's contents are
invented. Secrets never live in this repo (gitleaks runs in CI).

## License

Apache 2.0. Base models keep their own licenses, which will be listed in the model card.

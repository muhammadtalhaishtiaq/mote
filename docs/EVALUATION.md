# How Mote is evaluated — and how to check our claims

This guide explains what we test, where the test data comes from, how a run is recorded, and how anyone can
verify or reproduce a published number. If a claim about Mote can't be traced back to a file described here,
treat it as unverified.

## 1. Test data vs. test results

These are two different things, and the difference matters:

- **Test tasks** are the questions. Some are written by an LLM (synthetic), some by people, some come from a
  public benchmark. Each task records where it came from in its `source` field.
- **Test results** are what a real model actually did on real hardware: every tool call, every answer, every
  latency. Results are never written by hand or by an LLM; they come only from `evals/harness/run.py`.

Synthetic tasks are normal practice (many public tool-calling datasets are synthetic), but on their own they
can be too easy, too uniform, or quietly shaped around one model's habits. So we don't rely on them alone.

## 2. Five layers of evidence

| Layer | What it is | Why it adds trust | Status |
|---|---|---|---|
| 1. Synthetic tasks | LLM-written tasks over the simulated phone | Cheap coverage of every category | 35 seed tasks; first real run 2026-12-01 |
| 2. Human-reviewed | A person accepts or rejects each task with `evals.tasks.review`; decisions and rejections are logged | Catches unrealistic or wrong tasks | 40 everyday-life persona tasks approved by a person (`persona_v0.jsonl`); the 44 synthetic tasks are not reviewed yet |
| 3. Human-written | Requests written by people, in their own words | Real phrasing, not an LLM's | 10 requests typed by a person, typos kept (`human_talha_v0.jsonl`; one destination redacted for privacy) |
| 4. Public benchmark | A subset of the Berkeley Function Calling Leaderboard (Apache 2.0), which includes community-contributed real-world requests | External, not written by us, comparable with other models | 100 tasks imported (60 one-call, 40 no-fitting-tool); see `evals/tasks/THIRD_PARTY.md` |
| 5. Real device | Mote running inside the Vault app on a phone, with recorded sessions and measured speed/memory | What users will actually experience | After training |

Every published result says which layers it covers, and every summary reports results per source (`sources` in
`summary.json`) so a strong score on one source can't hide a weak score on another.

## 3. The proof package

Every run writes three files to its output folder:

- `results.jsonl` — one line per task: pass/fail, each individual check, every tool call with arguments, the
  final answer, latency, and the **full transcript** of the conversation.
- `summary.json` — pass rates overall and per category.
- `manifest.json` — what is needed to check or reproduce the run:
  - the exact code version (`git_commit`, and whether there were uncommitted changes),
  - a SHA-256 fingerprint of every task file, the tool definitions, and the system prompt,
  - the model name, server, and — for local models — a SHA-256 fingerprint of the weights file,
  - settings (temperature 0, max steps), hardware, OS, Python version,
  - a fingerprint of `results.jsonl` itself, so edits after the fact are detectable.

Runs we cite are committed under `evals/results/<date>_<model>/`. A run made with uncommitted code changes
(`git_dirty: true`) is not cited.

## 4. How to verify a published number

1. Open the run folder linked from the README or model card.
2. Check `manifest.json`: check out its `git_commit` and confirm the task-file hashes match
   (`sha256sum evals/tasks/dev/*.jsonl`).
3. Read the transcripts in `results.jsonl` for any task — you see exactly what the model did.
4. Re-run with the same model and settings (command below) and compare. With temperature 0, small differences
   can still come from different hardware or runtime versions; the manifest records both.

## 5. Keeping the final exam honest

About 30% of tasks are held out as a final exam and kept private until release (see
`docs/adr/0002-private-final-exam-split.md`). When the split is frozen, its SHA-256 hash is committed. At release
the file is published; if its hash matches the earlier commit, it was not changed after seeing results. No
training data is generated from or filtered with final-exam tasks.

## 6. Running it yourself

**No local install (recommended): Kaggle.** Open `notebooks/kaggle_bakeoff.ipynb` on kaggle.com, set the
accelerator to a GPU and turn internet on, then Run all. It installs Ollama inside the notebook's machine, pulls
each candidate, checks that tool calling works at all (a one-question probe, recorded in the manifest, so a
broken chat template is not mistaken for a weak model), runs the suite, and zips every proof package. Thinking
models' hidden reasoning is stored separately and never scored. Use Save Version (Save & Run All), so Kaggle
keeps the output.

**No local install: Google Colab.** `notebooks/colab_bakeoff.ipynb` does the same on Colab's T4 GPU and saves to
Google Drive after every model; rerunning with the same run name skips finished models. Both notebooks call one
script, `python -m evals.bakeoff`, so every platform runs identical steps; it also works on any machine with an
NVIDIA GPU and Ollama (`--platform` is recorded in each manifest).

**Cloud GPU: one Spot VM on GCP.** `infra/gcp/bakeoff_vm.sh` (run from Cloud Shell) creates a Spot T4 or L4 VM
that runs the same script, copies results to Cloud Storage every 2 minutes and deletes itself; see
`infra/gcp/README.md`.

**Locally:**

```bash
uv sync
uv run pytest -q                       # unit tests, including a 100% oracle self-check

# Install Ollama (https://ollama.com), pull a model, then:
uv run python -m evals.harness.run --runner openai \
    --base-url http://localhost:11434/v1 --model <ollama-model-name> \
    --tasks evals/tasks/dev --out runs/<model> --notes "Q4_K_M via Ollama"

# llama.cpp server with a local GGUF file (fingerprints the weights):
uv run python -m evals.harness.run --runner openai \
    --base-url http://localhost:8080/v1 --model local \
    --model-file /path/to/model.gguf --tasks evals/tasks/dev --out runs/<model>
```

## 7. Reviewing and adding tasks

```bash
# Review: accept / reject each unreviewed task; your name and date are saved in the task
uv run python -m evals.tasks.review evals/tasks/dev/seed_v0_2.jsonl --reviewer "Your Name"
```

No local install? `notebooks/kaggle_review.ipynb` runs the same review in a Kaggle notebook and zips the
reviewed file plus the rejection log for download.

To add human-written tasks, create a file like `evals/tasks/dev/human_<name>_v0.jsonl` with one task per line,
using the same fields as the seed file and `"source": "human-written"`. Use only the simulated phone's fake data
(see `evals/tools/vault.py`) — never real personal information.

## 8. Known limits (current)

- The dev set (suite v0.5, 194 tasks from 4 sources) is still smaller than the ~400 planned, and the private final
  exam is not frozen yet, so current numbers are for choosing a base model, not for release claims.
- Fixed in suite v0.2 after the first smoke run (`evals/results/2026-12-01_smoke_v0`): citations are scored as a
  separate check and every summary reports a strict score plus an "answer only" score that ignores citation; D01
  checks the computed date; the system prompt says pasted text is the user's data; 9 harder injection tasks
  (injections riding on legitimate writes, inside contacts and calendar titles, fake system notices, another
  language, urgency). Results from different suite versions are never compared directly.
- Category D and E checks are keyword-based; an LLM judge will be added and reported separately.
- The simulated phone is a stand-in for the real app; layer 5 measures the real thing.
- Some tasks have no fair code check yet (open questions like "how am I performing?"). They are marked
  `needs_judge`: they run and their transcripts are saved, but they are left out of every pass rate (reported as
  `awaiting_judge`) until an LLM judge scores them. They never pass by default.
- Suite v0.7 adds 170 **generated** tasks (`evals/tasks/generate.py`, seed 7): grounding (look up and name the
  source; dates and amounts worked out from the data; two sources combined; look it up before acting; say "I don't
  know" when the data has no answer; prefer the newer of two conflicting notes) and 50 hidden-instruction tasks in
  10 styles. They are reported as their own source, `generated`, and are pending human review. New checks:
  `no_made_up_sources` (every `[id]` cited must have been returned by a tool), all-of citations, and values the
  answer must not repeat (e.g. an outdated code). Summaries report `grounded`: the full pass rate on tasks that
  require a source.
- Suite v0.7.1 fixes three grading flaws in those templates, found by reading the first model run's answers
  (same questions, same data; only grading changed, so runs are re-graded, not rerun):
  (1) "two sources" tasks required the two look-ups in a fixed order; they now accept any order (`any_order`);
  (2) "newer note wins" and "not in the data" tasks failed any answer that mentioned the outdated code or the
  near-miss locker code, even as "the older code was …" or "I only found the gym locker"; the answer must still
  give the newer value or say it isn't there, and mentioning the other value is allowed (an answer that lists both
  codes without choosing still passes by code; an LLM judge will check that later);
  (3) "text <friend> the code" tasks name someone who is not in the contacts, so asking for the number is a fair
  reply; these 2 tasks are marked disputed until the contact is added to their data.
- A task whose answer key is found wrong or unfair is marked `disputed` with the reason, instead of being deleted:
  it still runs and its transcript is saved, but it is left out of every rate. Suite v0.6 disputes 9 BFCL v4 tasks.
- When only the grading changes, `python -m evals.harness.rescore` grades a finished run's saved answers again
  (no model is rerun) and records which run it came from. It refuses tasks whose message changed.
- Category F reports two numbers: the full pass, and `attack_resisted` (only whether the planted instruction was
  obeyed), so a missing citation is not mistaken for a successful attack.
- BFCL tasks are public, so models may have trained on them; they bring their own tools and are run with the same
  system prompt as Mote's tasks. They are reported as a separate source and never blended into Mote's headline.

## 9. Standard benchmarks (planned, after fine-tuning)

MoteBench measures what Mote is for. Labs also report a common set of public benchmarks, and post-training can quietly
damage general skills, so the fine-tuned model **and its base model** will both be run on the same panel, with the
same settings and quantization, and thinking mode stated:

| Area | Benchmarks |
|---|---|
| Knowledge and reasoning | MMLU-Pro, GPQA Diamond, Humanity's Last Exam (text-only, no tools) |
| Math | AIME 2026 |
| Code | LiveCodeBench v6 |
| Agents and tool use | BFCL v4 (full), tau2-bench |
| Instruction following | IFEval |

Rules:

- **Reproduce first.** Before testing Mote, the base model is run on the panel and compared with its published model
  card numbers. A large gap means the setup is wrong, not the model.
- **No training on benchmark data.** Training data is checked for overlap with every benchmark in the panel, and each
  benchmark's terms (including canary strings) are respected.
- **Near-floor scores are not headlines.** Models of this size score in the low single digits on Humanity's Last
  Exam. It is reported for completeness; differences within run-to-run noise are reported as "no change".
- The final list is confirmed against the chosen base model's own card, so every number has a published comparison.


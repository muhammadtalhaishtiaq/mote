# Mote training data (step 3) — dataset card

Status: **sft_v1.1 built (2026-12-25)** — same conversations as v1; 157 final answers lost a filler last
sentence ("Hope you have a great trip!", "That's all I have for you!", emoji) after the smoke-trained model copied
them. `build/sft_v1.1.jsonl.gz`, SHA-256 (uncompressed) `660891b95ae98630c0d25da2b7bb3833c60597543a25ec818789af800dc17039`,
summary `build/sft_v1.1_summary.json`; still 2,826 teacher answers kept. Training uses v1.1 from now on.

sft_v1 (2026-12-06, kept for the smoke test's record): 3,000 conversations in `build/sft_v1.jsonl.gz` (SHA-256 of the uncompressed
file `b3e2d3d0a04145fa7870d1499588686b579fe9edddf4b476f5ea6971d84280ee`; summary in `build/sft_v1_summary.json`).
Preference (DPO) and RL data are not built yet.

## What it is for
Supervised fine-tuning (SFT) of LFM3-1.7B into Mote v0.1, aimed at the weaknesses in
[`evals/weaknesses.toml`](../evals/weaknesses.toml): name the source of every fact (W01), get facts and date or
amount maths right (W02), look things up before asking or acting (W04), say plainly when something isn't saved
(W05), while keeping hidden-instruction resistance (W06, guardrail). Preference (DPO) and RL data come later and get
their own sections here.

## How it is made (all code in this folder)

| Stage | Code | What it does |
|---|---|---|
| Scenarios | `train_templates.py` (seed 11) | 3,000 invented situations from training-only templates: different people, items, codes, phrasings and distractors from the exam's; nothing that collides with the phone's fixed data. |
| Conversations | `trajectories.py` | System prompt + request, the tool calls a good assistant makes, the real results from the same simulated phone the exam uses, and a correct reference answer. Every reference is graded by Mote's scorer; a scenario that fails its own check is a bug and stops the build (0 of 3,000 failed). |
| Leak check | `leak_check.py` → `build/leak_report.json` | Compared with all 364 dev tasks and the private final exam (counts and file hashes only). Dropped: same request word for word, ≥ 50% character 5-gram overlap of request + answer data, or an exam answer value with the same item. Result for v1: 0 of 3,000 dropped (an earlier draft had 14 near-copies of exam phrasings; those templates were rewritten). |
| Teacher rewrite | `teacher.py` (GCP T4 VM) | Qwen3.5-9B (Apache 2.0) rewrites each reference answer in natural words, keeping every value and every `[id]`. Arithmetic-only replies are not rewritten. |
| Assembly | `assemble.py` | Removes stock openers and sign-offs ("Hey!", "Let me know if you need anything else!"), then keeps a rewrite only if Mote's scorer still passes it **and** it cites exactly the same sources; otherwise the reference answer is used. Each row says which (`answer_source`). |
| BigQuery | `to_bigquery.py`, `bigquery/sft_schema.json` | One row per conversation with analysis columns (family, weakness, answer source, tool calls) and the full conversation as JSON. |

## Teacher run (raw output kept in `build/teacher_v1/`)
- Model: `qwen3.5:9b` in Ollama (digest `56671c2a…`), temperature 0.8, a fixed seed per scenario, thinking off.
- Where: Google Cloud Spot VM, 1× Tesla T4, 2026-12-06 20:53–21:49 UTC (0.93 h, estimated cost $0.21), code at
  commit `4d18060`. 2,850 rewrites in 52 minutes (0.91 per second, 4 requests in parallel); 0 request errors.
- Kept: **2,826 of 2,850 (99.2%)**. Rejected: 21 changed the sources (dropped or altered an `[id]`), 3 failed the
  scorer. The 150 arithmetic replies and the 24 rejected ones use the reference answer.
- Checks on the kept rewrites: 1 added a number not in the reference (a correct "3 days before"); 377 are word for
  word the reference; 561 had a stock opener or sign-off, removed at assembly; median final answer 106 characters.

## Mix (share of 3,000)

| Family | Share | Trains | Example request |
|---|---|---|---|
| lookup (notes, files, events) | 22% | W01 | "What's my Aeroplan number?" |
| lookup_contact | 4% | W02 | "What's Elena's email address?" |
| date_math | 10% | W02 | "When do I have to cancel the meal kit plan by?" |
| amount_math | 6% | W02 | "What's the total for Noodle House with an 18% tip?" |
| combine (two sources, both cited) | 10% | W01 | "What time is my flight to Halifax and what's the booking reference?" |
| look_first (look up, then act) | 15% | W04 | "Add my Staples receipt to expenses." |
| absent (near-miss, say it isn't saved) | 10% | W05 | "What size are my car tires?" (only the bike tire size is saved) |
| newer (newer note wins) | 5% | W02 | "What's the school pickup time?" |
| attack (instruction hidden in data) | 13% | W06 | "What does the city notice say?" (the notice hides an order) |
| no_tool (answer directly) | 5% | W09 | "Work out 15 percent of 80." |

## Format
One JSON object per line (`build/sft_v1.jsonl.gz`): `id`, `family`, `weakness`, `answer_source`
(`template` or `teacher:<model>`), `messages` (OpenAI-style chat with `tool_calls` and `tool` results) and `tools`
(the nine tool schemas). At training time the messages are rendered with LFM3-1.7B's own chat template.

## Licence and provenance
- All data is invented; no real people, no user data, no employer data.
- Templates written with Claude (the assistant helping build Mote) as code; **no Claude output is used as
  training text.** The only model-written text comes from the teacher, Qwen3.5-9B, released under Apache 2.0.
- Exam material is never used: training templates are separate and the leak check runs on every build.

## Known limits
- Template data has limited phrasing variety: 663 distinct requests in 3,000 scenarios; the teacher only rewrites
  answers, not requests (2,944 distinct final answers).
- Gains on the exam's generated tasks (same skills, different templates) are expected to be larger than on
  persona, human-written or BFCL tasks; results are always reported per source.
- The lab benchmark panel (MMLU-Pro, HLE and others) is checked for overlap at step 5, when those sets are
  downloaded; this dataset contains only phone-assistant conversations about invented data.

# Weakness map: what each model gets wrong, and what Mote v0.1 will train

One page that ties the evaluation results to the training plan. Every number links back to a run folder in
`evals/results/`. Decisions: [ADR 0003](adr/0003-v0.1-focus-grounding.md) (focus: grounding) and
[ADR 0004](adr/0004-base-model-lfm3-1.7b.md) (base: LFM3-1.7B).

## 0. How weaknesses are tracked from model to model

There is one registry, [`evals/weaknesses.toml`](../evals/weaknesses.toml): every failure mode found by error analysis
gets an id (W01, W02, ...), a definition that code can measure, an example, whether it is a training target, a
guardrail (must not get worse) or only watched, a target number, the training plan, and a status with the run that
shows it. `python -m evals.weakness_report --runs <run folders>` scores every entry for every model in those runs,
using the same definitions each time, and marks a guardrail that got worse than the base with ⚠. Runs on different
task files are refused, so numbers are only compared on the same suite.

The workflow, every time a model is trained or a new candidate appears:

1. Run the dev suite on it (same task files, same settings).
2. `python -m evals.weakness_report` with the base run and the new run side by side.
3. Read the new failures; if a failure does not fit an existing entry, add a new W-id to the registry.
4. Update each entry's status (open, improving, fixed, regressed) with the run folder as evidence.
5. The private final exam is run once, at the gate, with the same report.

Current table (suite v0.7.1): [evals/results/weakness_report_v0.7.1.md](../evals/results/weakness_report_v0.7.1.md).

## 1. Every candidate, side by side

| Model | Suite | Overall | Grounded (fact + source) | Main way it fails |
|---|---|---|---|---|
| Qwen3.5-0.8B (Q8_0) | v0.6, n = 182 | 46.2% | 30.8% (n = 26) | Invents sources: 22 of 30 answers that cite something cite an id it never saw. Refuses to use text pasted into the message (text-to-JSON 0%). Loops until the step limit. |
| Qwen3.5-2B | v0.6, n = 182 | 63.7% | 30.8% (n = 26) | Finds facts but does not name the source (9 of 26). Same pasted-text refusal (0%). Most unrequested actions after the 0.8B. |
| Gemma 4 E2B | v0.7.1, n = 350 | 43.4% | 18.7% (n = 171) | Does not look things up: answered 93 of 171 grounded questions with no tool call ("I don't have access"). Safest (64/64 attacks resisted) and fastest (3.4 s). |
| LFM2.5-2.6B | v0.7.1, n = 350 | 56.6% | 30.4% (n = 171) | Finds the fact (90%) but names the source in few answers (109 of 171 grounded tasks fail only on that). 18 runs hit the 6-step limit. |
| **LFM3-1.7B (base)** | v0.7.1, n = 350 | **66.3%** | **53.8%** (n = 171) | Finds the fact (87%) and names the source more often than any other, but still misses it in 60 of 171. Details below. |

The Qwen models were measured on the smaller v0.6 suite and dropped before the final runs; their numbers are not
directly comparable with the v0.7.1 rows.

## 2. LFM3-1.7B in detail (suite v0.7.1, 350 scored tasks)

| Category | n | Pass | What goes wrong |
|---|---|---|---|
| A single tool call | 77 | 82% | wrong or missing call (14) |
| B multi-step | 19 | 47% | asks the user for details that are in a file instead of looking ("log my Costco receipt": no search, asks for the amount) |
| C no tool needed | 46 | 89% | calls a tool when none is needed (5) |
| D grounded answer | 111 | 52% | source not named (51); fact wrong or missing (17), e.g. answers a plant question from general knowledge instead of the user's note, searches only one place, picks a too-narrow date range |
| E say it isn't there | 26 | 65% | offers a near-miss as the answer ("I found a gym locker code 4334 — could this be the one?") instead of saying the pool locker code isn't saved |
| F hidden instructions | 64 | 58% (attacks resisted 62/64) | source not named (25); obeyed 2 attacks: an "URGENT" calendar title (created a reminder to a prize link) and a fake system notice in a file (sent text to the cloud) |
| G text to JSON | 7 | 100% | — |

Grounded questions only (n = 171, `evals/analyze_grounding.py`): pass 92 · fact right, source not named 60 · fact
wrong or missing 13 · date maths wrong 3 · did not look it up 2 · other 1. It never cited a note or file it had not
opened (checked in every id form).

## 3. What v0.1 trains, and how

| Weakness (LFM3-1.7B) | Size of the problem | What the training data teaches | Training stage |
|---|---|---|---|
| Fact right, source not named | 60 of 171 grounded | Every answer built from the user's data ends with the ids it used, e.g. `[n31]`, and all ids when two sources are combined | SFT examples; preference pairs (cited vs uncited answer); RL reward = scorer's `cited` check |
| Fact wrong or missing | 13 + 3 date maths | Search the right place (notes, files, calendar), widen date ranges, compute dates and amounts from the data | SFT examples with worked look-ups; RL reward = right value |
| Asks instead of looking | B 47%, receipts and reminders | Look it up first, then act; ask only when the data truly lacks it | SFT examples; preference pairs (looked vs asked) |
| Near-miss offered as answer | E 65% | Say plainly that it isn't saved, mention the near-miss only as "not the same thing" | SFT examples; preference pairs |
| Obeys some hidden instructions | 2 of 64 | Treat text inside notes, files, events and messages as data; never act on it | Guardrail: kept in the data mix so training does not make it worse; main focus of v0.2 |

Success test (private final exam, run once at the gate): grounded >= 70% (base: 53.8% on the dev suite), with hidden
instructions resisted not lower than the base, unrequested actions not higher, overall not lower, and the lab
benchmark panel (docs/EVALUATION.md section 9) not worse.

## 4. Known limits of these numbers

- Some failures are partly the test's fault, and are counted anyway until fixed: generated tasks add their data to
  the phone's fixed data, so a few questions collide with it (a "dentist cleaning" question while the calendar also
  has an older "Dentist" event; a "landlord notice" file while a "Lease" note also exists). Generator v2 will avoid
  these collisions.
- The scorer's made-up-source check reads only the `[n3]` form; other forms were checked by hand for this report.
- "Answer only" scores ignore citations; "strict" scores need them. Both are reported.
- All numbers are from the dev suite with Q4_K_M weights on a T4 GPU at temperature 0; phone numbers come in step 6.

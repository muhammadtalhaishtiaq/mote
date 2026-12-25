# Training (step 4)

| File | What it does |
|---|---|
| `format.py` | Renders a conversation with the base model's own chat template; only assistant turns (tool calls and final answers) are learned, everything else gets label -100. Rows that can't be masked safely are skipped and counted. |
| `hf_runner.py` | Runs a Hugging Face model (with or without a LoRA adapter) through the exam harness, so checkpoints are graded by the same loop, tools and scorer as the Ollama runs. Parses LFM3's XML tool calls. |
| `diag_generate.py` | Loads the model and writes 48 tokens per dtype on a real exam prompt, with special tokens left in: a two-minute check that generation works on the current GPU and library versions. |
| `sft.py` | LoRA supervised fine-tuning with Transformers + PEFT, with an optional before/after evaluation on held-out training-style scenarios (seed 99, never trained on) and a dev-suite sample. Writes `metrics.json` (versions, GPU, data hash, settings, losses, scores). |

First run: `notebooks/colab_sft_smoke.ipynb` (free Colab T4, 100 steps on 800 conversations) to check the path
before the full SFT run. Install for a GPU machine:
`pip install "transformers>=5.15,<5.24" peft accelerate` (see the `train` group in `pyproject.toml`).

## Library versions (found Dec 25, 2026)

LFM3 runs from LiquidAI's own Hub code (`trust_remote_code=True`), which has to match the installed
transformers:

| transformers | What happens |
|---|---|
| ≤ 5.14 | the Hub code fails to import (`use_kernel_func_from_hub_with_fallback` is missing) |
| 5.15 – 5.23 | works: the first exam prompt gives a clean `find_contact` tool call, 20 tokens in 1.4 s on a T4 |
| ≥ 5.24 | loads, but the KV-cache argument was renamed (`past_key_values` → `cache`). The first token is right and the rest is garbage, so every exam answer came back empty and the baseline read 0% |

Also on 5.27, transformers swaps LFM3's conv layer for a downloaded "Hub kernel" (`kernels-community/mamba-ssm`)
whose signature no longer matches, and loading fails. `sft.py` sets `USE_HUB_KERNELS=0`, and `sft.py` stops
before training if one greedy call on a fixed prompt does not produce a valid tool call.

Scores from the smoke test are a pipeline check, not results: 30 tasks per set is too few to claim an
improvement, and the dev sample is not the private final exam.

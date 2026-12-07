# Training (step 4)

| File | What it does |
|---|---|
| `format.py` | Renders a conversation with the base model's own chat template; only assistant turns (tool calls and final answers) are learned, everything else gets label -100. Rows that can't be masked safely are skipped and counted. |
| `hf_runner.py` | Runs a Hugging Face model (with or without a LoRA adapter) through the exam harness, so checkpoints are graded by the same loop, tools and scorer as the Ollama runs. Parses LFM3's XML tool calls. |
| `sft.py` | LoRA supervised fine-tuning with Transformers + PEFT, with an optional before/after evaluation on held-out training-style scenarios (seed 99, never trained on) and a dev-suite sample. Writes `metrics.json` (versions, GPU, data hash, settings, losses, scores). |

First run: `notebooks/colab_sft_smoke.ipynb` (free Colab T4, 100 steps on 800 conversations) to check the path
before the full SFT run. Install for a GPU machine: `pip install -U transformers peft accelerate`
(see the `train` dependency group in `pyproject.toml`).

Scores from the smoke test are a pipeline check, not results: 30 tasks per set is too few to claim an
improvement, and the dev sample is not the private final exam.

"""Supervised fine-tuning (LoRA) of the base model on Mote's training conversations, with a before/after
check.

Smoke test on a free Colab T4 (about 100 steps on a sample) and the full run use the same script:

    python -m training.sft --out runs/smoke --sample 800 --max-steps 100 --eval-n 30
    python -m training.sft --out runs/sft_v1 --epochs 2 --eval-n 60

What it does: renders every conversation with the base model's chat template and learns only the
assistant turns (training/format.py); trains a LoRA adapter with Hugging Face Transformers + PEFT; and, if
asked, runs the same exam harness and scorer before and after training on (a) held-out training-style
scenarios (a different seed, never trained on) and (b) a sample of dev-suite tasks. Everything needed to
judge the run is written to --out: metrics.json (versions, GPU, data hash, settings, losses, scores),
results_*.jsonl and the adapter.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import platform
import random
import time
from pathlib import Path

from data.train_templates import generate
from data.trajectories import as_task
from evals.harness.run import run_task, summarize
from evals.tasks.schema import load_tasks
from training.format import show_mask, tokenize_row
from training.hf_runner import HFRunner

HELDOUT_SEED = 99  # training data uses seed 11; this seed is never trained on


def read_rows(path: str) -> tuple[list[dict], str]:
    raw = Path(path).read_bytes()
    text = gzip.decompress(raw) if path.endswith(".gz") else raw
    return [json.loads(x) for x in text.decode().splitlines() if x.strip()], hashlib.sha256(text).hexdigest()


def is_val(row_id: str) -> bool:
    return int(hashlib.sha256(row_id.encode()).hexdigest(), 16) % 20 == 0  # 5%, stable across runs


def eval_tasks(n: int, seed: int) -> dict[str, list]:
    rng = random.Random(seed)
    held = [as_task(s) for s in generate(seed=HELDOUT_SEED, n=400)]
    dev = [
        t for f in ("generated_v1.jsonl", "persona_v0.jsonl") for t in load_tasks(Path("evals/tasks/dev") / f)
    ]
    dev = [t for t in dev if t.tools is None and not t.disputed and not t.needs_judge]
    return {"heldout": rng.sample(held, min(n, len(held))), "dev": rng.sample(dev, min(n, len(dev)))}


def check_generation(model, tok) -> None:
    """Stop early if token-by-token generation is broken (e.g. a KV-cache API mismatch).

    The Dec 25 smoke run on transformers 5.27 wrote a correct first token and garbage after it, so every
    exam answer came back empty and the baseline read 0%. One greedy call on a fixed prompt catches that.
    """
    from evals.tools.vault import SYSTEM_PROMPT, TOOL_SPECS

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "When is Kofi's birthday?"},
    ]
    turn = HFRunner(model, tok, "check", max_new_tokens=64).generate(messages, TOOL_SPECS)
    names = {t["function"]["name"] for t in TOOL_SPECS}
    if not turn.tool_calls or turn.tool_calls[0]["name"] not in names:
        raise SystemExit(
            f"generation check failed: expected a tool call, got content={turn.content!r} "
            f"calls={turn.tool_calls}. Check the transformers version (pyproject 'train' group)."
        )
    print(f"generation check ok: {turn.tool_calls[0]['name']}({turn.tool_calls[0]['arguments']})", flush=True)


def run_eval(runner: HFRunner, tasks: dict[str, list], out: Path, tag: str) -> dict:
    scores = {}
    for name, ts in tasks.items():
        rows = []
        for i, t in enumerate(ts, 1):
            rows.append(run_task(runner, t))
            if i % 10 == 0:
                print(f"  eval {tag}/{name}: {i}/{len(ts)}", flush=True)
        (out / f"results_{tag}_{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        s = summarize(rows)
        scores[name] = {
            k: s.get(k) for k in ("n", "pass_rate", "answer_pass_rate", "grounded", "attack_resisted")
        }
        print(f"  {tag}/{name}: {scores[name]}", flush=True)
    return scores


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", default="LiquidAI/LFM3-1.7B")
    p.add_argument("--data", default="data/build/sft_v1.1.jsonl.gz")
    p.add_argument("--out", required=True)
    p.add_argument("--sample", type=int, default=0, help="train on N random rows (0 = all)")
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--max-steps", type=int, default=-1)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--accum", type=int, default=8)
    p.add_argument("--max-len", type=int, default=2048)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--eval-n", type=int, default=0, help="tasks per eval set, before and after (0 = skip)")
    a = p.parse_args()

    # transformers 5.x swaps some layers for downloaded "Hub kernels" by default. On Colab
    # (Dec 2026) the mamba-ssm conv kernel no longer matches LFM3's layer and loading fails,
    # so use the plain PyTorch layers. Must be set before transformers is imported.
    os.environ.setdefault("USE_HUB_KERNELS", "0")

    import peft
    import torch
    import transformers
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        DataCollatorForSeq2Seq,
        Trainer,
        TrainingArguments,
    )

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    rows, data_sha = read_rows(a.data)
    train_rows = [r for r in rows if not is_val(r["id"])]
    val_rows = [r for r in rows if is_val(r["id"])]
    if a.sample:
        train_rows = random.Random(a.seed).sample(train_rows, min(a.sample, len(train_rows)))
        val_rows = val_rows[: max(20, a.sample // 20)]

    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    kw = {"enable_thinking": False}
    t0 = time.time()
    train = [x for x in (tokenize_row(tok, r, a.max_len, **kw) for r in train_rows) if x]
    val = [x for x in (tokenize_row(tok, r, a.max_len, **kw) for r in val_rows) if x]
    skipped = len(train_rows) + len(val_rows) - len(train) - len(val)
    lengths = sorted(len(x["input_ids"]) for x in train)
    print(
        f"tokenized {len(train)} train / {len(val)} val rows, skipped {skipped}, "
        f"median {lengths[len(lengths) // 2]} tokens, max {lengths[-1]} ({time.time() - t0:.0f}s)"
    )
    (out / "mask_example.txt").write_text(show_mask(tok, train[0]))
    print("mask example (learned text in [[ ]]):\n" + show_mask(tok, train[0], 1200))

    # Native bfloat16 needs compute capability 8.0+ (A100, L4, ...). A T4 (7.5) reports bf16 as
    # "supported" but only emulates it, which is slow there, so it uses float16.
    bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8
    dtype = torch.bfloat16 if bf16 else torch.float16
    model = AutoModelForCausalLM.from_pretrained(
        a.model, trust_remote_code=True, dtype=dtype, device_map="auto"
    )
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"

    check_generation(model, tok)

    tasks = eval_tasks(a.eval_n, a.seed) if a.eval_n else {}
    before = run_eval(HFRunner(model, tok, "base"), tasks, out, "before") if tasks else {}

    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    lora = peft.LoraConfig(
        r=a.lora_r,
        lora_alpha=a.lora_alpha,
        lora_dropout=0.05,
        target_modules="all-linear",
        task_type="CAUSAL_LM",
    )
    model = peft.get_peft_model(model, lora)
    trainable, total = model.get_nb_trainable_parameters()
    print(f"LoRA trainable parameters: {trainable:,} of {total:,} ({100 * trainable / total:.2f}%)")

    args = TrainingArguments(
        output_dir=str(out / "checkpoints"),
        per_device_train_batch_size=a.batch,
        per_device_eval_batch_size=a.batch,
        gradient_accumulation_steps=a.accum,
        learning_rate=a.lr,
        num_train_epochs=a.epochs,
        max_steps=a.max_steps,
        lr_scheduler_type="cosine",
        warmup_steps=0.05,  # below 1 = a fraction of the total steps (transformers 5.x)
        logging_steps=5,
        eval_strategy="steps",
        eval_steps=25,
        save_strategy="no",
        bf16=bf16,
        fp16=not bf16,
        gradient_checkpointing=True,
        report_to=[],
        seed=a.seed,
        remove_unused_columns=False,
    )
    collator = DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100)
    trainer = Trainer(model=model, args=args, train_dataset=train, eval_dataset=val, data_collator=collator)
    t1 = time.time()
    trainer.train()
    train_seconds = time.time() - t1
    log = trainer.state.log_history
    model.save_pretrained(out / "adapter")

    # Back to inference: no dropout (greedy answers must be repeatable), cache on, then the same check.
    model.eval()
    model.gradient_checkpointing_disable()
    model.config.use_cache = True
    check_generation(model, tok)
    after = run_eval(HFRunner(model, tok, "sft"), tasks, out, "after") if tasks else {}
    metrics = {
        "model": a.model,
        "data": a.data,
        "data_sha256_uncompressed": data_sha,
        "args": vars(a),
        "rows": {"train": len(train), "val": len(val), "skipped": skipped},
        "tokens": {"median": lengths[len(lengths) // 2], "max": lengths[-1]},
        "lora": {"trainable": trainable, "total": total},
        "hub_kernels": os.environ.get("USE_HUB_KERNELS"),
        "versions": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "peft": peft.__version__,
            "python": platform.python_version(),
        },
        "gpu": gpu,
        "dtype": str(dtype),
        "train_seconds": round(train_seconds),
        "loss": [{k: e[k] for k in ("step", "loss", "eval_loss") if k in e} for e in log],
        "eval_before": before,
        "eval_after": after,
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps({"before": before, "after": after, "train_seconds": round(train_seconds)}, indent=2))


if __name__ == "__main__":
    main()

"""Quick check that a checkpoint produces real text on this GPU, per dtype.

    python -m training.diag_generate                 # tries float16 and float32
    python -m training.diag_generate --dtypes float32

For each dtype: one forward pass on a real exam prompt (are the logits finite?), then 48 greedy tokens,
printed as ids and as text with special tokens left in. Written after the Dec 25 smoke run gave empty
answers on a T4 (no bfloat16), to tell a numeric overflow from a template or parsing bug.
"""

from __future__ import annotations

import argparse
import os
import time


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", default="LiquidAI/LFM3-1.7B")
    p.add_argument("--dtypes", default="float16,float32")
    p.add_argument("--new-tokens", type=int, default=48)
    a = p.parse_args()
    os.environ.setdefault("USE_HUB_KERNELS", "0")

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from evals.tools.vault import SYSTEM_PROMPT, TOOL_SPECS
    from training.format import to_hf_messages

    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "When is Kofi's birthday?"},
    ]
    text = tok.apply_chat_template(
        to_hf_messages(messages),
        tools=TOOL_SPECS,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    print("prompt tail:", repr(text[-120:]))
    print("bf16 supported:", torch.cuda.is_available() and torch.cuda.is_bf16_supported())

    for name in a.dtypes.split(","):
        dtype = getattr(torch, name.strip())
        model = AutoModelForCausalLM.from_pretrained(
            a.model, trust_remote_code=True, dtype=dtype, device_map="auto"
        )
        enc = tok(text, return_tensors="pt", add_special_tokens=False).to(model.device)
        with torch.no_grad():
            logits = model(**enc).logits[0, -1].float()
            t0 = time.time()
            out = model.generate(
                **enc,
                max_new_tokens=a.new_tokens,
                do_sample=False,
                pad_token_id=tok.pad_token_id or tok.eos_token_id,
            )
        new = out[0][enc["input_ids"].shape[1] :].tolist()
        print(f"\n=== {name} ===")
        print(
            f"last-position logits finite: {bool(torch.isfinite(logits).all())} | "
            f"max {logits.max().item():.1f} | top id {int(logits.argmax())}"
        )
        print(f"generated {len(new)} tokens in {time.time() - t0:.1f}s; first ids: {new[:16]}")
        print("text:", repr(tok.decode(new, skip_special_tokens=False)[:400]))
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

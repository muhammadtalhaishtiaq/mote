import gzip
import json
from pathlib import Path

from training.format import IGNORE, show_mask, to_hf_messages, tokenize_row
from training.hf_runner import parse_tool_calls


class FakeTok:
    """Character-level tokenizer with a tiny chat template, enough to test masking."""

    eos_token = pad_token = None

    def apply_chat_template(self, messages, tools=None, tokenize=False, add_generation_prompt=False, **kw):
        out = f"<tools>{len(tools or [])}</tools>"
        for m in messages:
            body = m["content"] or ""
            for c in m.get("tool_calls") or []:
                fn = c["function"]
                params = "".join(f"<parameter={k}>{v}</parameter>" for k, v in fn["arguments"].items())
                body += f"<tool_call><function={fn['name']}>{params}</function></tool_call>"
            out += f"<|{m['role']}|>{body}<|end|>"
        if add_generation_prompt:
            out += "<|assistant|>"
        return out

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        return {"input_ids": [ord(c) for c in text], "offset_mapping": [(i, i + 1) for i in range(len(text))]}

    def decode(self, ids):
        return "".join(chr(i) for i in ids)


def first_row():
    return json.loads(gzip.open(Path("data/build/sft_v1.jsonl.gz")).readline())


def test_only_assistant_turns_are_learned():
    tok, row = FakeTok(), first_row()
    sample = tokenize_row(tok, row, max_len=100_000)
    learned = "".join(
        chr(i) for i, lab in zip(sample["input_ids"], sample["labels"], strict=True) if lab != IGNORE
    )
    final = row["messages"][-1]["content"]
    assert final in learned
    assert row["messages"][1]["content"] not in learned  # the user's request is context
    assert "You are Mote" not in learned  # so is the system prompt
    assert "<function=" in learned  # tool calls are learned
    assert "[[" in show_mask(tok, sample)


def test_too_long_rows_are_skipped():
    assert tokenize_row(FakeTok(), first_row(), max_len=10) is None


def test_arguments_become_dicts():
    msgs = to_hf_messages(first_row()["messages"])
    calls = [c for m in msgs for c in m.get("tool_calls") or []]
    assert calls and all(isinstance(c["function"]["arguments"], dict) for c in calls)
    assert all(m["content"] is not None for m in msgs)


def test_parse_lfm3_xml_tool_calls():
    text = ("Let me check.<tool_call><function=search_notes><parameter=query>book club</parameter></function>"
            "</tool_call><tool_call><function=add_expense><parameter=amount>42.5</parameter>"
            "<parameter=merchant>MEC</parameter></function></tool_call>")  # fmt: skip
    visible, calls = parse_tool_calls(text)
    assert visible == "Let me check."
    assert calls[0]["name"] == "search_notes" and calls[0]["arguments"] == {"query": "book club"}
    assert calls[1]["arguments"] == {"amount": 42.5, "merchant": "MEC"}


def test_parse_json_tool_call_and_plain_answer():
    _, calls = parse_tool_calls(
        '<tool_call>{"name": "list_events", "arguments": {"start_date": "2026-12-01"}}</tool_call>'
    )
    assert calls == [{"id": "call_0", "name": "list_events", "arguments": {"start_date": "2026-12-01"}}]
    assert parse_tool_calls("Your code is 1234 [n5].") == ("Your code is 1234 [n5].", [])

"""Flatten the SFT dataset into BigQuery rows (standard library only, so it runs in Cloud Shell as is).

    python3 data/to_bigquery.py data/build/sft_v1.jsonl.gz /tmp/sft_v1_bq.jsonl
    bq mk --dataset --location=US llm-train-e2e:mote
    bq load --source_format=NEWLINE_DELIMITED_JSON mote.sft_v1 /tmp/sft_v1_bq.jsonl \
        data/bigquery/sft_schema.json

One row per training conversation: the labels used for analysis as columns, the full conversation as a JSON
string (`messages_json`) so nothing is lost. Schema: data/bigquery/sft_schema.json.
"""

import gzip
import json
import sys


def rows(path: str):
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            msgs = r["messages"]
            calls = [c["function"]["name"] for m in msgs for c in (m.get("tool_calls") or [])]
            yield {
                "id": r["id"],
                "dataset_version": "sft_v1",
                "family": r["family"],
                "weakness": r["weakness"],
                "answer_source": r["answer_source"],
                "user_message": next(m["content"] for m in msgs if m["role"] == "user"),
                "final_answer": msgs[-1]["content"],
                "tool_calls": calls,
                "n_tool_calls": len(calls),
                "n_messages": len(msgs),
                "messages_json": json.dumps(msgs),
            }


def main() -> None:
    src, dst = sys.argv[1], sys.argv[2]
    n = 0
    with open(dst, "w") as out:
        for row in rows(src):
            out.write(json.dumps(row) + "\n")
            n += 1
    print(f"wrote {n} rows to {dst}")


if __name__ == "__main__":
    main()

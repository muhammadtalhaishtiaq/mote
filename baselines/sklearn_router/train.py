"""Classic-ML baseline: predict which tool (or "none") a request needs first.

TF-IDF (word + character n-grams) + logistic regression, scored with leave-one-out cross-validation so every
task is predicted by a model that never saw it. This is the number a language model has to beat on tool
choice. With the small v0 seed set it is a smoke test; it becomes meaningful once the full suite exists.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.pipeline import FeatureUnion, make_pipeline

from evals.tasks.schema import Task, load_tasks


def label(task: Task) -> str:
    return task.calls[0].name if task.calls else "none"


def build_model():
    features = FeatureUnion(
        [
            ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
        ]
    )
    return make_pipeline(features, LogisticRegression(max_iter=2000, C=10.0))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--tasks", default="evals/tasks/dev")
    p.add_argument("--out", default="runs/sklearn_router")
    args = p.parse_args()

    # The router predicts among the fixed Vault tools, so tasks that bring their own tools
    # (public benchmarks) are excluded here.
    tasks = [t for t in load_tasks(args.tasks) if t.tools is None]
    texts = [t.message for t in tasks]
    y = [label(t) for t in tasks]
    pred = cross_val_predict(build_model(), texts, y, cv=LeaveOneOut())
    acc = sum(a == b for a, b in zip(pred, y, strict=True)) / len(y)

    rows = [{"id": t.id, "label": a, "pred": b} for t, a, b in zip(tasks, y, pred, strict=True)]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "predictions.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    summary = {
        "model": "tfidf+logreg",
        "cv": "leave-one-out",
        "n": len(y),
        "first_tool_accuracy": round(acc, 3),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"sklearn router: first-tool accuracy {acc:.1%} (leave-one-out, n={len(y)})")


if __name__ == "__main__":
    main()

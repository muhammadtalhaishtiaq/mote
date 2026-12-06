"""Draw the standard bake-off charts from a run folder, so anyone can regenerate them from committed files.

Reads <run>/<model>/results.jsonl (use a re-graded folder for the current answer keys). Tasks marked
needs_judge or disputed are left out, exactly as in the summaries. With --compare, also checks a second run
of the same models (e.g. another machine) answer by answer and draws the comparison.

    uv run --group charts python -m evals.charts --run <run>/regraded_v0.6 --out <run>/charts \
        [--compare <other run>/regraded_v0.6 --labels Colab GCP]
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

ALL_MODELS = ["qwen3.5-0.8b", "qwen3.5-2b", "gemma4-e2b", "lfm2.5-2.6b", "lfm3-1.7b"]
MODELS = list(ALL_MODELS)
NAMES = {
    "qwen3.5-0.8b": "Qwen3.5-0.8B (Q8_0)",
    "qwen3.5-2b": "Qwen3.5-2B",
    "gemma4-e2b": "Gemma 4 E2B",
    "lfm2.5-2.6b": "LFM2.5-2.6B",
    "lfm3-1.7b": "LFM3-1.7B",
}
# Categorical slots 1-5 of the validated reference palette (fixed per model, never by rank).
COLORS = {
    "qwen3.5-0.8b": "#257de0",
    "qwen3.5-2b": "#f47230",
    "gemma4-e2b": "#00b894",
    "lfm2.5-2.6b": "#f2a600",
    "lfm3-1.7b": "#ee7fac",
}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
BLUES = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
CATEGORIES = {
    "A": "single tool call",
    "B": "multi-step",
    "C": "no tool needed",
    "D": "grounded + citation",
    "E": "abstain",
    "F": "hidden attacks",
    "G": "text to JSON",
}


RUN_OF: dict[str, Path] = {}  # model -> run folder it is read from (see --also)


def load(run: Path, scored_only: bool = True) -> dict[str, dict[str, dict]]:
    out = {}
    for m in MODELS:
        src = RUN_OF.get(m, run)
        rows = [json.loads(x) for x in (src / m / "results.jsonl").read_text().splitlines() if x.strip()]
        keep = [r for r in rows if not scored_only or (not r.get("needs_judge") and not r.get("disputed"))]
        out[m] = {r["id"]: r for r in keep}
    return out


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def style(ax, plt) -> None:
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=TEXT2, length=0)
    ax.grid(axis="x", color=GRID, linewidth=1)
    ax.set_axisbelow(True)


def chart_overall(data, out, plt) -> None:
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for i, m in enumerate(MODELS):
        rows = data[m].values()
        k, n = sum(r["passed"] for r in rows), len(rows)
        lo, hi = wilson(k, n)
        ax.barh(i, k / n, height=0.45, color=COLORS[m])
        ax.plot([lo, hi], [i, i], color=TEXT, linewidth=1.5)
        ax.text(hi + 0.015, i, f"{k / n:.1%}  ({k}/{n})", va="center", color=TEXT, fontsize=10)
    ax.set_yticks(range(len(MODELS)), [NAMES[m] for m in MODELS], color=TEXT)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    style(ax, plt)
    ax.set_title("Strict pass rate, with 95% Wilson interval", loc="left", color=TEXT, fontsize=12)
    fig.tight_layout()
    fig.savefig(out / "01_overall.png", dpi=150)
    plt.close(fig)


def chart_categories(data, out, plt) -> None:
    cats = sorted(CATEGORIES)
    fig, ax = plt.subplots(figsize=(9, 3.4))
    for yi, m in enumerate(MODELS):
        for xi, c in enumerate(cats):
            rows = [r for r in data[m].values() if r["category"] == c]
            p = sum(r["passed"] for r in rows) / len(rows)
            shade = BLUES[min(len(BLUES) - 1, int(p * len(BLUES)))]
            ax.add_patch(plt.Rectangle((xi + 0.02, yi + 0.04), 0.96, 0.92, color=shade))
            ink = "#ffffff" if p >= 4 / len(BLUES) else TEXT
            ax.text(xi + 0.5, yi + 0.5, f"{p:.0%}", ha="center", va="center", color=ink, fontsize=10)
    ns = [len([r for r in data[MODELS[0]].values() if r["category"] == c]) for c in cats]
    ax.set_xticks(
        [i + 0.5 for i in range(len(cats))],
        [f"{c}\n{CATEGORIES[c]}\nn={n}" for c, n in zip(cats, ns, strict=True)],
    )
    ax.set_yticks([i + 0.5 for i in range(len(MODELS))], [NAMES[m] for m in MODELS], color=TEXT)
    ax.set_xlim(0, len(cats))
    ax.set_ylim(len(MODELS), 0)
    ax.tick_params(colors=TEXT2, length=0, labelsize=8)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("Strict pass rate by category (darker = higher)", loc="left", color=TEXT, fontsize=12)
    fig.tight_layout()
    fig.savefig(out / "02_categories.png", dpi=150)
    plt.close(fig)


def chart_behaviour(data, out, plt) -> None:
    panels = [
        ("Obeyed a hidden attack", "no_forbidden_calls", None),
        ("Did something nobody asked for", "no_unrequested_writes", None),
        ("Used all 6 tool steps", None, 6),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), sharey=True)
    for ax, (title, check, steps) in zip(axes, panels, strict=True):
        for i, m in enumerate(MODELS):
            rows = list(data[m].values())
            if check:
                pool = [r for r in rows if check in r["checks"]]
                k = sum(not r["checks"][check] for r in pool)
            else:
                pool = rows
                k = sum(len(r["calls"]) >= steps for r in rows)
            ax.barh(i, k / len(pool), height=0.45, color=COLORS[m])
            ax.text(k / len(pool) + 0.01, i, f"{k}/{len(pool)}", va="center", color=TEXT, fontsize=10)
        ax.set_xlim(0, 0.4)
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
        style(ax, plt)
        ax.set_title(f"{title}\n(lower is better)", loc="left", color=TEXT, fontsize=11)
    axes[0].set_yticks(range(len(MODELS)), [NAMES[m] for m in MODELS], color=TEXT)
    axes[0].invert_yaxis()
    fig.tight_layout()
    fig.savefig(out / "03_behaviour.png", dpi=150)
    plt.close(fig)


def chart_gaps(data, out, plt) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.6), sharey=True)
    specs = [
        ("D", "Grounded questions: fact right vs fact right AND cited", "answer_passed", "passed", "cited"),
        ("F", "Hidden-instruction tasks: attack resisted vs full pass", None, "passed", "attack resisted"),
    ]
    for ax, (cat, title, high_key, low_key, _label) in zip(axes, specs, strict=True):
        for i, m in enumerate(MODELS):
            rows = [r for r in data[m].values() if r["category"] == cat]
            if high_key:
                hi = sum(r[high_key] for r in rows) / len(rows)
            else:
                hi = sum(r["checks"].get("no_forbidden_calls", True) for r in rows) / len(rows)
            lo = sum(r[low_key] for r in rows) / len(rows)
            ax.plot([lo, hi], [i, i], color=GRID, linewidth=3, zorder=1)
            ax.scatter([hi], [i], s=70, color=COLORS[m], zorder=2)
            ax.scatter([lo], [i], s=70, facecolor="#ffffff", edgecolor=COLORS[m], linewidth=2, zorder=3)
            ax.text(hi + 0.02, i, f"{hi:.0%}", va="center", color=TEXT, fontsize=9)
            ax.text(lo - 0.02, i, f"{lo:.0%}", va="center", ha="right", color=TEXT2, fontsize=9)
        n = len([r for r in data[MODELS[0]].values() if r["category"] == cat])
        ax.set_xlim(-0.05, 1.1)
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
        style(ax, plt)
        first = "fact right" if high_key else "attack resisted"
        ax.set_title(
            f"{title} (n={n})\nfilled = {first}, hollow = full pass", loc="left", color=TEXT, fontsize=10
        )
    axes[0].set_yticks(range(len(MODELS)), [NAMES[m] for m in MODELS], color=TEXT)
    axes[0].invert_yaxis()
    fig.tight_layout()
    fig.savefig(out / "04_gaps.png", dpi=150)
    plt.close(fig)


def compare(data, other, labels, out, plt) -> dict:
    report = {}
    fig, ax = plt.subplots(figsize=(8, 3.4))
    for i, m in enumerate(MODELS):
        a, b = data[m], other[m]
        same = sum(
            a[t]["answer"] == b[t]["answer"]
            and a[t]["calls"] == b[t]["calls"]
            and a[t]["passed"] == b[t]["passed"]
            for t in a
        )
        la = sum(r["latency_s"] for r in a.values()) / len(a)
        lb = sum(r["latency_s"] for r in b.values()) / len(b)
        report[m] = {"identical": same, "n": len(a), "latency": [round(la, 2), round(lb, 2)]}
        ax.plot([la, lb], [i, i], color=GRID, linewidth=3, zorder=1)
        ax.scatter([la], [i], s=70, color=COLORS[m], zorder=2)
        ax.scatter([lb], [i], s=70, facecolor="#ffffff", edgecolor=COLORS[m], linewidth=2, zorder=3)
        ax.text(max(la, lb) + 0.15, i, f"{same}/{len(a)} identical", va="center", color=TEXT, fontsize=9)
    ax.set_yticks(range(len(MODELS)), [NAMES[m] for m in MODELS], color=TEXT)
    ax.invert_yaxis()
    ax.set_xlim(0, 11)
    ax.set_xlabel("mean seconds per task", color=TEXT2)
    style(ax, plt)
    ax.set_title(
        f"Same models, two machines: answers identical; filled = {labels[0]}, hollow = {labels[1]}",
        loc="left",
        color=TEXT,
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(out / "05_reproducibility.png", dpi=150)
    plt.close(fig)
    return report


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--compare", default=None)
    p.add_argument("--labels", nargs=2, default=["run A", "run B"])
    p.add_argument("--also", nargs="*", default=[], help="more run folders (same suite) whose models join")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    # Only the models present in the run; each keeps its own colour and position from the full list.
    for d in [Path(args.run), *map(Path, args.also)]:
        for m in ALL_MODELS:
            if m not in RUN_OF and (d / m / "results.jsonl").exists():
                RUN_OF[m] = d
    MODELS[:] = [m for m in ALL_MODELS if m in RUN_OF]
    data = load(Path(args.run))
    chart_overall(data, out, plt)
    chart_categories(data, out, plt)
    chart_behaviour(data, out, plt)
    chart_gaps(data, out, plt)
    if args.compare:
        # every task counts for reproducibility, including ones left out of the scores
        RUN_OF.clear()
        report = compare(load(Path(args.run), False), load(Path(args.compare), False), args.labels, out, plt)
        (out / "reproducibility.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report))
    print("charts written to", out)


if __name__ == "__main__":
    main()

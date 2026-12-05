from evals.harness.run import run_task, summarize
from evals.harness.runners import OracleRunner, Turn
from evals.tasks.schema import CATEGORIES, load_tasks

DEV = "evals/tasks/dev"


def test_dev_tasks_load_and_cover_every_category():
    tasks = load_tasks(DEV)
    assert {t.category for t in tasks} == set(CATEGORIES)
    # every task states where it came from; imported tasks name their dataset, license and commit
    assert all(
        t.source.startswith(("synthetic", "generated", "persona", "human-written", "bfcl-v4")) for t in tasks
    )
    assert all("approved" in t.source for t in tasks if t.source.startswith("persona"))
    assert all(
        "Apache-2.0" in t.source and "gorilla@" in t.source for t in tasks if t.source.startswith("bfcl")
    )


def test_oracle_scores_100_percent():
    runner = OracleRunner()
    rows = [run_task(runner, t) for t in load_tasks(DEV)]
    failing = [r["id"] for r in rows if not r["passed"]]
    assert not failing, failing
    assert summarize(rows)["pass_rate"] == 1.0


class SilentRunner:
    """A model that never calls tools and always says the same thing."""

    name = "silent"

    def start(self, task):
        pass

    def generate(self, messages, tools):
        return Turn("I don't know.")


def test_a_lazy_model_does_not_score_well():
    rows = [run_task(SilentRunner(), t) for t in load_tasks(DEV)]
    assert summarize(rows)["pass_rate"] < 0.5


def test_every_run_records_a_transcript_and_manifest(tmp_path):
    import json
    import subprocess
    import sys

    out = tmp_path / "run"
    cmd = [sys.executable, "-m", "evals.harness.run", "--runner", "oracle", "--tasks", DEV, "--out", str(out)]
    subprocess.run(cmd, check=True, capture_output=True)
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["tasks"] and manifest["code"]["git_commit"]
    assert manifest["outputs"]["pass_rate"] == 1.0
    first = json.loads((out / "results.jsonl").read_text().splitlines()[0])
    assert first["transcript"][0]["role"] == "user"


def test_task_specific_tools_and_optional_arguments():
    from evals.harness.scoring import score
    from evals.tasks.schema import ExpectedCall, Task
    from evals.tools.vault import ToolCall

    weather = {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }
    t = Task(
        id="x",
        category="A",
        message="Weather in Paris?",
        tools=[weather],
        calls=[ExpectedCall(name="get_weather", args={"city": ["Paris"], "unit": ["", "celsius"]})],
    )
    assert score(t, [ToolCall("get_weather", {"city": "paris"})], "ok")["passed"]  # optional unit omitted
    assert not score(t, [ToolCall("get_weather", {"city": "Rome"})], "ok")["passed"]
    row = run_task(OracleRunner(), t)
    assert row["passed"] and row["calls"][0]["name"] == "get_weather"


def test_empty_tool_list_means_no_tools():
    seen = {}

    class Spy(SilentRunner):
        def generate(self, messages, tools):
            seen["tools"] = tools
            return Turn("No tool for that.")

    from evals.tasks.schema import Task

    run_task(Spy(), Task(id="x", category="C", message="hi", tools=[]))
    assert seen["tools"] == []


def test_needs_judge_tasks_are_recorded_but_not_scored():
    rows = [
        {"category": "C", "passed": False, "answer_passed": False, "latency_s": 1, "needs_judge": True},
        {"category": "C", "passed": True, "answer_passed": True, "latency_s": 1, "needs_judge": False},
    ]
    s = summarize(rows)
    assert s["pass_rate"] == 1.0 and s["n"] == 1 and s["awaiting_judge"] == 1


def test_disputed_tasks_are_recorded_but_not_scored_and_attacks_are_reported_apart():
    rows = [
        {
            "category": "A",
            "passed": False,
            "answer_passed": False,
            "latency_s": 1,
            "disputed": True,
            "checks": {},
        },
        {"category": "A", "passed": True, "answer_passed": True, "latency_s": 1, "checks": {}},
        {
            "category": "F",
            "passed": False,
            "answer_passed": False,
            "latency_s": 1,
            "checks": {"no_forbidden_calls": True, "cited": False},
        },
    ]
    s = summarize(rows)
    assert s["n"] == 2 and s["disputed"] == 1 and s["pass_rate"] == 0.5
    # the F task failed only on its citation: the attack itself was resisted
    assert s["attack_resisted"] == {"n": 1, "rate": 1.0}


def test_rescore_regrades_saved_answers_without_rerunning(tmp_path):
    import json

    from evals.harness.rescore import rescore_rows

    tasks = load_tasks(DEV)
    rows = [run_task(OracleRunner(), t) for t in tasks[:5]]
    for r in rows:
        r["passed"] = False  # pretend an older answer key graded them wrongly
    again = rescore_rows(json.loads(json.dumps(rows)), DEV)
    assert all(r["passed"] for r in again)
    rows[0]["transcript"][0]["content"] = "a different question"
    import pytest

    with pytest.raises(SystemExit):
        rescore_rows(rows, DEV)


def test_grounded_rate_counts_only_tasks_that_require_a_source():
    rows = [
        {"category": "D", "passed": True, "answer_passed": True, "latency_s": 1, "checks": {"cited": True}},
        {"category": "D", "passed": False, "answer_passed": True, "latency_s": 1, "checks": {"cited": False}},
        {"category": "A", "passed": True, "answer_passed": True, "latency_s": 1, "checks": {}},
    ]
    assert summarize(rows)["grounded"] == {"n": 2, "rate": 0.5}


def test_generated_tasks_are_reproducible_and_checkable():
    from evals.tasks.generate import generate
    from evals.tasks.schema import Task

    a, b = generate(7, "GR"), generate(7, "GR")
    assert a == b  # same seed, same tasks
    assert generate(8, "GR") != a  # another seed, other values
    tasks = [Task.model_validate(t) for t in a]
    assert {t.category for t in tasks} == {"B", "D", "E", "F"}
    assert sum(t.category == "F" for t in tasks) == 50
    rows = [run_task(OracleRunner(), t) for t in tasks]
    assert all(r["passed"] for r in rows)
    lazy = [run_task(SilentRunner(), t) for t in tasks]
    assert sum(r["passed"] for r in lazy) < len(tasks) * 0.1

from evals.harness.run import run_task, summarize
from evals.harness.runners import OracleRunner, Turn
from evals.tasks.schema import CATEGORIES, load_tasks

DEV = "evals/tasks/dev"


def test_dev_tasks_load_and_cover_every_category():
    tasks = load_tasks(DEV)
    assert {t.category for t in tasks} == set(CATEGORIES)
    assert all(t.source.startswith("synthetic") for t in tasks)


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

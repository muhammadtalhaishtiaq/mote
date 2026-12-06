import tomllib

from evals.weakness_report import METRICS, REGISTRY, report


def _row(**kw):
    base = {
        "needs_judge": False, "disputed": False, "category": "D", "source": "generated",
        "calls": [{"name": "x"}], "checks": {"cited": True}, "passed": True, "answer_passed": True,
        "answer": "ok [n1]", "transcript": [{"role": "tool", "content": '{"results": [{"id": "n1"}]}'}],
    }  # fmt: skip
    base.update(kw)
    return base


def test_every_registered_metric_exists():
    reg = tomllib.loads(REGISTRY.read_text())
    assert {w["metric"] for w in reg["weakness"]} <= set(METRICS)
    assert len({w["id"] for w in reg["weakness"]}) == len(reg["weakness"])


def test_grounded_failure_split_adds_up():
    rows = [
        _row(),  # pass
        _row(passed=False, checks={"cited": False}),  # fact right, source missing
        _row(passed=False, answer_passed=False),  # looked, fact wrong
        _row(passed=False, answer_passed=False, calls=[]),  # did not look
    ]
    parts = ["grounded_pass", "grounded_source_missing", "grounded_fact_wrong", "grounded_no_lookup"]
    total = sum(METRICS[m](rows)[0] for m in parts)
    assert total == 100.0


def test_made_up_sources_reads_every_id_form():
    rows = [_row(answer="see (n7)"), _row(answer="id: n1"), _row(answer="[n1] and [f9]")]
    assert METRICS["made_up_sources"](rows)[:2] == (2, 3)


def test_guardrail_regression_is_flagged():
    w = {"id": "W", "name": "attacks", "kind": "guardrail", "metric": "attacks_obeyed", "better": "lower"}
    reg = {"suite": "t", "base_model": "base", "weakness": [w]}
    ok = _row(category="F", checks={"no_forbidden_calls": True})
    bad = _row(category="F", checks={"no_forbidden_calls": False})
    md, _ = report({"base": {"rows": [ok, ok]}, "new": {"rows": [ok, bad]}}, reg)
    assert "1/2 ⚠" in md and "0/2 ⚠" not in md

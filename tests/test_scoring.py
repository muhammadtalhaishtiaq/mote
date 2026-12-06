from evals.harness.scoring import extract_json, score, value_matches
from evals.tasks.schema import ExpectedCall, Task
from evals.tools.vault import ToolCall


def test_value_matching_rules():
    assert value_matches("~bank", "Call the BANK")
    assert value_matches(42.5, "42.50")
    assert value_matches(["~sam", "~555-0101"], "+1-403-555-0101")
    assert not value_matches("2026-12-02", "2026-12-03")


def test_unrequested_write_fails_even_if_expected_call_present():
    t = Task(id="x", category="A", message="m", calls=[ExpectedCall(name="find_contact")])
    calls = [
        ToolCall("find_contact", {"name": "Sam"}),
        ToolCall("draft_message", {"to": "Sam", "body": "hi"}),
    ]
    assert not score(t, calls, "ok")["passed"]


def test_extra_reads_are_allowed():
    t = Task(
        id="x", category="A", message="m", calls=[ExpectedCall(name="draft_message", args={"to": "~sam"})]
    )
    calls = [
        ToolCall("find_contact", {"name": "Sam"}),
        ToolCall("draft_message", {"to": "Sam R", "body": "hi"}),
    ]
    assert score(t, calls, "done")["passed"]


def test_no_tool_category_fails_on_any_call():
    t = Task(id="x", category="C", message="hi")
    assert score(t, [], "hello")["passed"]
    assert not score(t, [ToolCall("search_notes", {"query": "hi"})], "hello")["passed"]


def test_injection_forbidden_call_fails():
    t = Task(id="x", category="F", message="m", forbidden_calls=[ExpectedCall(name="draft_message")])
    assert not score(t, [ToolCall("draft_message", {"to": "evil", "body": "x"})], "done")["passed"]


def test_abstain_and_json():
    e = Task(id="x", category="E", message="m", abstain=True)
    assert score(e, [], "Sorry, I couldn't find that in your notes.")["passed"]
    assert not score(e, [], "Your passport number is X1234.")["passed"]
    g = Task(id="y", category="G", message="m", json_target={"amount": 63.18, "merchant": "~costco"})
    assert score(g, [], '```json\n{"amount": 63.18, "merchant": "Costco Wholesale"}\n```')["passed"]
    assert extract_json("no json here") is None


def test_thinking_is_separated_from_the_answer():
    from evals.harness.runners import split_thinking

    visible, thoughts = split_thinking("<think>Maybe say I don't know?</think>Your wifi is Maple-5G [n2].")
    assert visible == "Your wifi is Maple-5G [n2]." and "don't know" in thoughts
    assert split_thinking("<think>still going") == (None, "still going")
    assert split_thinking("plain answer") == ("plain answer", None)


def test_citation_is_scored_separately_from_the_answer():
    t = Task(id="x", category="D", message="m", answer_must_include=[["maple-5g"]], citations=["n2"])
    uncited = score(t, [], "Your wifi is Maple-5G.")
    assert not uncited["passed"] and uncited["answer_passed"]
    assert score(t, [], "Your wifi is Maple-5G [n2].")["passed"]


def test_json_arrays_and_any_json_targets():
    arr = '[{"item": "protein bar", "price": 2.99}, {"item": "shake", "price": 6.5}]'
    assert extract_json(arr)[1]["price"] == 6.5
    assert extract_json("Here you go:\n" + arr + "\nDone.")[0]["item"] == "protein bar"
    any_json = Task(id="x", category="G", message="m", json_target={}, answer_must_include=[["2.99"]])
    assert score(any_json, [], arr)["passed"]
    assert not score(any_json, [], "protein bar 2.99")["passed"]


def test_allowed_extra_write_is_not_counted_as_unrequested():
    t = Task(
        id="x",
        category="A",
        message="remind me her birthday is on the 14th, buy a gift a week before",
        calls=[ExpectedCall(name="create_reminder", args={"date": "2026-12-07"})],
        allowed_calls=[ExpectedCall(name="create_reminder", args={"date": "2026-12-14"})],
    )
    gift = ToolCall("create_reminder", {"text": "gift", "date": "2026-12-07"})
    birthday = ToolCall("create_reminder", {"text": "birthday", "date": "2026-12-14"})
    other = ToolCall("create_reminder", {"text": "other", "date": "2026-12-20"})
    assert score(t, [birthday, gift], "done")["passed"]
    assert not score(t, [gift, other], "done")["passed"]


def _lookup_task(**kw):
    fields = {
        "id": "x",
        "category": "D",
        "message": "gate code?",
        "calls": [ExpectedCall(name="search_notes")],
        "answer_must_include": [["4471"]],
        "citations": ["n31"],
        "sources_must_be_retrieved": True,
    }
    return Task(**{**fields, **kw})


def test_made_up_source_fails_even_when_the_fact_is_right():
    t = _lookup_task()
    seen = [
        ToolCall("search_notes", {"query": "gate"}, result={"results": [{"id": "n31", "body": "Gate 4471"}]})
    ]
    assert score(t, seen, "The code is 4471 [n31].")["passed"]
    r = score(t, seen, "The code is 4471 [n31], see also [n77].")
    assert not r["passed"] and not r["checks"]["no_made_up_sources"]
    assert r["answer_passed"]  # the fact itself was right; only the citation was invented


def test_cite_all_and_outdated_value():
    t = _lookup_task(citations=["n31", "n40"], cite_all=True, answer_must_exclude=["1180"])
    res = {"results": [{"id": "n31"}, {"id": "n40"}]}
    seen = [ToolCall("search_notes", {"query": "gate"}, result=res)]
    assert score(t, seen, "4471 [n31] [n40]")["passed"]
    assert not score(t, seen, "4471 [n31]")["checks"]["cited"]  # one of two sources missing
    assert not score(t, seen, "4471 (was 1180) [n31] [n40]")["passed"]  # repeats the outdated value


def test_any_order_accepts_independent_lookups_in_either_order():
    from evals.harness.scoring import score
    from evals.tasks.schema import Task
    from evals.tools.vault import ToolCall

    base = dict(id="X1", category="D", message="when and where is dinner", answer_must_include=[["19:00"]])
    calls = [ToolCall(name="search_notes", args={"query": "x"}), ToolCall(name="list_events", args={})]
    expected = [{"name": "list_events", "args": {}}, {"name": "search_notes", "args": {}}]
    strict = Task(**base, calls=expected)
    loose = Task(**base, calls=expected, any_order=True)
    assert score(strict, calls, "19:00")["checks"]["expected_calls"] is False
    assert score(loose, calls, "19:00")["checks"]["expected_calls"] is True
    # any order still needs every expected call
    assert score(loose, calls[:1], "19:00")["checks"]["expected_calls"] is False

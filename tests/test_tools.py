import json

from evals.tools.vault import TOOL_NAMES, TOOL_SPECS, VaultEnv


def test_nine_tools_with_valid_specs():
    assert len(TOOL_SPECS) == 9
    for spec in TOOL_SPECS:
        params = spec["function"]["parameters"]
        assert set(params["required"]) <= set(params["properties"])


def test_every_tool_has_an_implementation():
    env = VaultEnv()
    for name in TOOL_NAMES:
        assert hasattr(env, f"_t_{name}")


def test_calls_are_recorded_and_writes_change_state():
    env = VaultEnv()
    env.execute("create_reminder", {"text": "call bank", "date": "2026-12-02"})
    assert env.calls[0].name == "create_reminder"
    assert env.state["reminders"][0]["date"] == "2026-12-02"


def test_search_finds_notes_and_bad_args_do_not_crash():
    env = VaultEnv()
    out = json.loads(env.execute("search_notes", {"query": "wifi network"}))
    assert [n["id"] for n in out["results"]] == ["n2"]
    bad = json.loads(env.execute("search_notes", {"wrong": "x"}))
    assert "error" in bad
    unknown = json.loads(env.execute("send_money", {}))
    assert "error" in unknown


def test_setup_adds_items_without_leaking_between_tasks():
    a = VaultEnv.from_setup({"notes": [{"id": "n6", "title": "x", "body": "y"}]})
    b = VaultEnv.from_setup(None)
    assert len(a.state["notes"]) == len(b.state["notes"]) + 1

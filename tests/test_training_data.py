import re

from data.assemble import choose
from data.leak_check import norm, shingles
from data.train_templates import PEOPLE, generate
from data.trajectories import build, check
from evals.tasks.generate import FRIENDS


def test_every_scenario_passes_its_own_reference():
    for s in generate(seed=3, n=300):
        assert check(s, s["reference"])["passed"], s["id"]


def test_reference_without_sources_fails_where_sources_are_required():
    cited = [s for s in generate(seed=4, n=200) if s.get("citations")]
    assert cited
    for s in cited:
        assert not check(s, re.sub(r"\[[a-z]\d+\]", "", s["reference"]))["passed"], s["id"]


def test_training_people_are_not_exam_people():
    assert not set(PEOPLE) & set(FRIENDS)


def test_conversation_has_real_tool_results():
    s = next(s for s in generate(seed=5, n=50) if s["plan"])
    msgs, calls = build(s)
    assert msgs[0]["role"] == "system" and msgs[1]["role"] == "user"
    assert [m["role"] for m in msgs[2:4]] == ["assistant", "tool"]
    assert len(calls) == len(s["plan"])


def test_teacher_rewrite_kept_only_when_still_correct():
    s = next(s for s in generate(seed=6, n=100) if s.get("citations"))
    ids = " ".join(f"[{c}]" for c in re.findall(r"\[([a-z]\d+)\]", s["reference"]))
    assert choose(s, "Sure! " + s["reference"])[1] == "teacher"
    assert choose(s, re.sub(r"\[[a-z]\d+\]", "", s["reference"]))[1] == "template"  # sources dropped
    assert choose(s, f"No idea, sorry. {ids}")[1] == "template"  # scorer fails it
    assert choose(s, None)[1] == "template"


def test_leak_helpers():
    assert norm("What's the Code?!") == "what s the code"
    a, b = shingles("how many days until the marathon"), shingles("how many days until the marathon")
    assert len(a & b) / len(a | b) == 1.0


def test_tidy_removes_padding_but_keeps_content():
    from data.assemble import tidy

    assert (
        tidy("Hey! Your code is 1234 [n5]. Let me know if you need anything else!")
        == "Your code is 1234 [n5]."
    )
    assert tidy("It's 15:40 [n1].") == "It's 15:40 [n1]."

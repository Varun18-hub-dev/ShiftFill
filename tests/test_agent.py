import json
from pathlib import Path

import pytest

from shiftfill import rules
from shiftfill.agent import Outbox, run_case, run_case_rules
from shiftfill.generate import load_world
from shiftfill.llm import ScriptedModel

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def world():
    return load_world(ROOT / "data/world.json")


@pytest.fixture(scope="module")
def cases():
    return json.loads((ROOT / "data/cases_test.json").read_text())


def first_with_candidates(world, cases):
    for c in cases:
        if not c["gold"]["escalate"]:
            shift = next(s for s in world["shifts"] if s["id"] == c["gold"]["shift_id"])
            return c, shift
    raise AssertionError


def test_every_candidate_passes_every_hard_rule(world):
    for shift in world["shifts"]:
        allowed, excluded = rules.filter_candidates(world, shift)
        assert shift["caregiver_id"] in excluded  # the person who cancelled is never offered
        for c in allowed:
            assert rules.check(world, shift, world["caregivers_by_id"][c["id"]]) == []


def test_blocked_and_double_booked_are_excluded(world):
    shift = world["shifts"][0]
    client = world["clients_by_id"][shift["client_id"]]
    for cid in client["blocked"]:
        assert "blocked by client" in rules.check(world, shift, world["caregivers_by_id"][cid])
    busy = [s for s in world["shifts"] if s["date"] == shift["date"] and s["start"] == shift["start"]
            and s["id"] != shift["id"]]
    for s in busy:
        reasons = rules.check(world, shift, world["caregivers_by_id"][s["caregiver_id"]])
        assert any(r.startswith("busy") for r in reasons)


def test_happy_path(world, cases):
    case, shift = first_with_candidates(world, cases)
    best = case["gold"]["acceptable"][0]
    m = ScriptedModel([{"shift_id": shift["id"]}, {"ranking": [best], "reason": "x"}, {"sms": "Hi, can you cover?"}])
    res = run_case(m, world, case)
    assert res["status"] == "proposed" and res["ranking"][0] == best and res["sms"]


def test_invented_caregiver_is_rejected_then_retried(world, cases):
    case, shift = first_with_candidates(world, cases)
    allowed, excluded = rules.filter_candidates(world, shift)
    forbidden = next(iter(excluded))  # exists, but fails a hard rule
    m = ScriptedModel([{"shift_id": shift["id"]}, {"ranking": [forbidden, "CG99"]},
                       {"ranking": [allowed[0]["id"]]}, {"sms": "Hi"}])
    res = run_case(m, world, case)
    assert res["ranking"] == [allowed[0]["id"]]
    assert res["rank_trace"]["attempts"][0]["invalid_ids"] == [forbidden, "CG99"]
    assert "Choose only from" in m.prompts[2]


def test_model_that_never_gives_a_valid_id_escalates(world, cases):
    case, shift = first_with_candidates(world, cases)
    m = ScriptedModel([{"shift_id": shift["id"]}, {"ranking": ["CG99"]}, {"ranking": ["CG98"]}])
    assert run_case(m, world, case)["status"] == "escalate"


def test_unknown_shift_escalates(world, cases):
    case, _ = first_with_candidates(world, cases)
    res = run_case(ScriptedModel([{"shift_id": "SH999"}]), world, case)
    assert res["status"] == "escalate" and res["parse_trace"]["rejected"] == "SH999"


def test_no_candidates_escalates_without_asking_the_model_to_rank(world, cases):
    case = next(c for c in cases if c["gold"]["escalate"])
    m = ScriptedModel([{"shift_id": case["gold"]["shift_id"]}])
    assert run_case(m, world, case)["status"] == "escalate"
    assert m.usage.calls == 1


def test_baseline_runs_on_all_cases(world, cases):
    for c in cases:
        assert run_case_rules(world, c)["status"] in ("proposed", "escalate")


def test_nothing_is_sent_without_a_decision(tmp_path, world, cases):
    case, shift = first_with_candidates(world, cases)
    res = run_case_rules(world, case)
    box = Outbox(tmp_path / "outbox.jsonl")
    assert not box.path.exists()
    rec = box.decide(res, approved=False)
    assert rec["decision"] == "rejected"

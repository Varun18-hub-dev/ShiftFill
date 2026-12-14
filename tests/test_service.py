import json
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from shiftfill import rules
from shiftfill.llm import ScriptedModel
from shiftfill.service import Service
from shiftfill.simulator import CaregiverSimulator
from shiftfill.store import Store

ROOT = Path(__file__).resolve().parents[1]
CASES = json.loads((ROOT / "data/cases_test.json").read_text())
CASE = next(c for c in CASES if not c["gold"]["escalate"] and len(c["gold"]["acceptable"]) >= 1)


def setup(mode="auto", engine="llm", replies=None, sim=None):
    st = Store(world_path=ROOT / "data/world.json")
    st.reset(clock=CASE["sent_at"])
    st.set_meta("mode", mode)
    st.set_meta("engine", engine)
    model = ScriptedModel(replies or [])
    return st, Service(st, model_factory=lambda: model, simulator=sim), model


def allowed_and_excluded(st):
    sh = st.shift(CASE["gold"]["shift_id"])
    view = st.world()
    allowed, excluded = rules.filter_candidates(view, sh)
    return [c["id"] for c in allowed if c["id"] != CASE["caregiver_id"]], [k for k in excluded if k != CASE["caregiver_id"]]


def open_steps():
    return [{"tool": ("find_my_shifts",)}, {"tool": ("open_shift", {"shift_id": CASE["gold"]["shift_id"]})}]


def test_full_llm_loop_with_approval_of_assignment():
    st0 = Store(world_path=ROOT / "data/world.json")
    st0.reset(clock=CASE["sent_at"])
    good, _ = allowed_and_excluded(st0)
    cg = good[0]
    st, svc, model = setup(mode="approve_assignment", replies=open_steps() + [
        {"tool": ("list_candidates",)},
        {"tool": [("send_offer", {"caregiver_id": cg, "text": "Hi, can you cover Wed 8-12? Reply YES/NO"}),
                  ("wait", {"minutes": 20})]},
        {"tool": ("record_reply", {"caregiver_id": cg, "decision": "accept"})},
        {"tool": ("assign", {"caregiver_id": cg})},
    ])
    job = svc.inbound_sms(CASE["caregiver_id"], CASE["message"])
    assert st.job(job)["status"] == "waiting" and st.shift(CASE["gold"]["shift_id"])["status"] == "open"
    svc.inbound_sms(cg, "no problem, I'll be there")  # reply routed to the same job
    assert st.job(job)["status"] == "approval"
    assert st.shift(CASE["gold"]["shift_id"])["status"] == "open"  # nothing assigned before approval
    ap = st.approvals()[0]
    svc.decide(ap["id"], True)
    assert st.job(job)["status"] == "filled" and st.shift(CASE["gold"]["shift_id"])["caregiver_id"] == cg
    assert any("Confirmed" in m["text"] for m in st.messages(cg))


def test_guardrails_block_forbidden_offer_assign_without_accept_and_client_name():
    st, svc, _ = setup(replies=open_steps())
    job = st.create_job(CASE["caregiver_id"], CASE["message"], "llm")
    svc.call_tool(job, "open_shift", {"shift_id": CASE["gold"]["shift_id"]})
    good, bad = allowed_and_excluded(st)
    assert "refused" in svc.call_tool(job, "send_offer", {"caregiver_id": bad[0], "text": "hi"})
    assert "refused" in svc.call_tool(job, "send_offer", {"caregiver_id": "CG99", "text": "hi"})
    client = st.ref["clients_by_id"][st.shift(CASE["gold"]["shift_id"])["client_id"]]
    assert "refused" in svc.call_tool(job, "send_offer", {"caregiver_id": good[0],
                                                          "text": f"Shift with {client['name']}"})
    assert svc.call_tool(job, "send_offer", {"caregiver_id": good[0], "text": "Can you cover?"})["sent"]
    assert "refused" in svc.call_tool(job, "assign", {"caregiver_id": good[0]})          # no accept yet
    assert "refused" in svc.call_tool(job, "record_reply", {"caregiver_id": good[0], "decision": "accept"})  # no reply
    assert "refused" in svc.call_tool(job, "send_offer", {"caregiver_id": good[0], "text": "again"})  # duplicate
    blocked = [e for e in st.events(job) if e["actor"] == "guardrail"]
    assert len(blocked) == 6


def test_cannot_open_someone_elses_shift():
    st, svc, _ = setup()
    job = st.create_job(CASE["caregiver_id"], CASE["message"], "llm")
    other = next(s for s in st.world()["shifts"] if s["caregiver_id"] not in (CASE["caregiver_id"], None))
    assert "refused" in svc.call_tool(job, "open_shift", {"shift_id": other["id"]})


def test_outstanding_offer_cap():
    st, svc, _ = setup()
    job = st.create_job(CASE["caregiver_id"], CASE["message"], "llm")
    svc.call_tool(job, "open_shift", {"shift_id": CASE["gold"]["shift_id"]})
    good, _ = allowed_and_excluded(st)
    if len(good) < 3:
        pytest.skip("needs 3 candidates")
    for cg in good[:2]:
        assert svc.call_tool(job, "send_offer", {"caregiver_id": cg, "text": "Can you cover?"})["sent"]
    assert "refused" in svc.call_tool(job, "send_offer", {"caregiver_id": good[2], "text": "Can you cover?"})


def test_approve_offers_mode_sends_nothing_until_approved():
    st0 = Store(world_path=ROOT / "data/world.json")
    st0.reset(clock=CASE["sent_at"])
    cg = allowed_and_excluded(st0)[0][0]
    st, svc, _ = setup(mode="approve_offers", replies=open_steps() + [
        {"tool": ("send_offer", {"caregiver_id": cg, "text": "Can you cover?"})}, {"tool": ("wait",)}])
    job = svc.inbound_sms(CASE["caregiver_id"], CASE["message"])
    assert st.job(job)["status"] == "approval"
    assert not [m for m in st.messages(cg) if m["direction"] == "out"]
    svc.decide(st.approvals()[0]["id"], True)
    assert [m for m in st.messages(cg) if m["direction"] == "out"]
    assert st.job(job)["status"] == "waiting"


def test_deadline_escalates_and_withdraws_offers():
    st, svc, _ = setup(engine="rules")
    job = svc.inbound_sms(CASE["caregiver_id"], CASE["message"])
    sh = st.shift(CASE["gold"]["shift_id"])
    svc.tick(until=datetime.fromisoformat(f"{sh['date']}T{sh['start']}") - timedelta(minutes=59))
    j = st.job(job)
    assert j["status"] in ("filled", "needs_human")
    if j["status"] == "needs_human":
        assert all(o["status"] != "sent" for o in st.offers(job))


def test_model_without_tools_is_nudged_then_waits():
    st, svc, _ = setup(replies=[{"content": "thinking"}, {"content": "still thinking"}])
    job = svc.inbound_sms(CASE["caregiver_id"], CASE["message"])
    assert st.job(job)["status"] == "waiting"


def test_rules_engine_end_to_end_with_simulator():
    st, svc, _ = setup(engine="rules", sim=CaregiverSimulator("t"))
    job = svc.inbound_sms(CASE["caregiver_id"], CASE["message"])
    sh = st.shift(CASE["gold"]["shift_id"])
    svc.tick(until=datetime.fromisoformat(f"{sh['date']}T{sh['start']}"))
    assert st.job(job)["status"] in ("filled", "needs_human")
    kinds = [e["kind"] for e in st.events(job)]
    assert kinds[:3] == ["new_text", "find_my_shifts", "open_shift"]


def test_state_survives_restart(tmp_path):
    db = tmp_path / "s.db"
    st = Store(db, world_path=ROOT / "data/world.json")
    st.reset(clock=CASE["sent_at"])
    svc = Service(st)
    job = svc.inbound_sms(CASE["caregiver_id"], CASE["message"])
    st2 = Store(db, world_path=ROOT / "data/world.json")
    assert st2.job(job)["shift_id"] == st.job(job)["shift_id"] is not None
    assert len(st2.events(job)) == len(st.events(job)) > 0


def test_shift_labels_say_today_and_tomorrow():
    st, svc, _ = setup()
    job = st.create_job(CASE["caregiver_id"], CASE["message"], "llm")
    out = svc.call_tool(job, "find_my_shifts", {})
    assert any("(tomorrow)" in x or "(today)" in x for x in out["shifts"]) or len(out["shifts"]) <= 1
    assert out["now"].split()[0] in ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")


def test_caregiver_can_flag_wrong_shift_and_a_human_takes_over():
    st, svc, _ = setup(engine="rules")
    job = svc.inbound_sms(CASE["caregiver_id"], CASE["message"])
    ack = [m for m in st.messages(CASE["caregiver_id"]) if m["direction"] == "out"][0]["text"]
    assert "Reply WRONG" in ack
    svc.inbound_sms(CASE["caregiver_id"], "WRONG, I meant the other one")
    j = st.job(job)
    assert j["status"] == "needs_human" and "wrong shift" in j["outcome"]
    assert all(o["status"] != "sent" for o in st.offers(job))


def test_silent_offer_expires_and_agent_is_told():
    st0 = Store(world_path=ROOT / "data/world.json")
    st0.reset(clock=CASE["sent_at"])
    cg = allowed_and_excluded(st0)[0][0]
    st, svc, model = setup(replies=open_steps() + [
        {"tool": [("send_offer", {"caregiver_id": cg, "text": "Can you cover?"}), ("wait", {"minutes": 30})]},
        {"tool": ("wait", {"minutes": 30})},
        {"tool": ("escalate", {"reason": "nobody left"})}])
    job = svc.inbound_sms(CASE["caregiver_id"], CASE["message"])
    svc.tick(minutes=65)
    assert st.offer_for(job, cg)["status"] == "expired"
    assert any("expired" in p for p in model.prompts)


def test_simulated_replies_survive_a_restart(tmp_path):
    db = tmp_path / "s.db"
    st = Store(db, world_path=ROOT / "data/world.json")
    st.reset(clock=CASE["sent_at"])
    st.set_meta("mode", "auto")
    svc = Service(st, simulator=CaregiverSimulator("r"), persist_sim=True)
    job = svc.inbound_sms(CASE["caregiver_id"], CASE["message"])
    pending = len(svc.sim.pending)
    st2 = Store(db, world_path=ROOT / "data/world.json")  # "restart"
    svc2 = Service(st2, simulator=CaregiverSimulator("r"), persist_sim=True)
    assert len(svc2.sim.pending) == pending
    sh = st2.shift(st2.job(job)["shift_id"])
    svc2.tick(until=datetime.fromisoformat(f"{sh['date']}T{sh['start']}"))
    assert st2.job(job)["status"] in ("filled", "needs_human")


# ---------------------------------------------------------------- family and caregiver apps

def future_shift_of(st, caregiver_id=None):
    now = st.now()
    for s in sorted(st.world()["shifts"], key=lambda x: (x["date"], x["start"])):
        if datetime.fromisoformat(f"{s['date']}T{s['start']}") > now + timedelta(hours=6) and \
                (caregiver_id is None or s["caregiver_id"] == caregiver_id) and s["caregiver_id"]:
            return s


def test_app_cancel_opens_exact_shift_and_claim_needs_approval():
    st, svc, _ = setup(mode="approve_assignment", engine="rules")
    sh = future_shift_of(st)
    job = svc.app_cancel(sh["caregiver_id"], sh["id"], "flu")
    assert st.job(job)["shift_id"] == sh["id"] and st.shift(sh["id"])["status"] == "open"
    allowed, excluded = rules.filter_candidates(st.world(), st.shift(sh["id"]))
    taker = next(c["id"] for c in allowed if c["id"] != sh["caregiver_id"])
    assert svc.claim(taker, sh["id"]) == "waiting for the coordinator"
    with pytest.raises(ValueError):  # a second person can't jump in while one is being confirmed
        svc.claim(next(c["id"] for c in allowed if c["id"] not in (taker, sh["caregiver_id"])), sh["id"])
    svc.decide(st.approvals()[0]["id"], True)
    assert st.shift(sh["id"])["caregiver_id"] == taker and st.job(job)["status"] == "filled"


def test_claim_respects_hard_rules_and_canceller():
    st, svc, _ = setup(engine="rules")
    sh = future_shift_of(st)
    svc.app_cancel(sh["caregiver_id"], sh["id"], "")
    _, excluded = rules.filter_candidates(st.world(), st.shift(sh["id"]))
    bad = next(k for k in excluded if k != sh["caregiver_id"])
    with pytest.raises(ValueError, match="can't take"):
        svc.claim(bad, sh["id"])
    with pytest.raises(ValueError, match="you cancelled"):
        svc.claim(sh["caregiver_id"], sh["id"])


def test_family_request_and_cancel():
    st, svc, _ = setup(engine="rules", sim=CaregiverSimulator("f"))
    client = st.ref["clients"][0]["id"]
    day = (st.now() + timedelta(days=1)).date().isoformat()
    free = next(b for b in ("08:00", "13:00", "18:00") if not any(
        x["client_id"] == client and x["date"] == day and x["start"] == b for x in st.world()["shifts"]))
    sid, job = svc.family_request(client, day, free, "prefers Spanish")
    assert st.shift(sid)["status"] == "open" and "Spanish" in st.notes(client)
    with pytest.raises(ValueError):
        svc.family_request(client, day, free)  # same slot twice
    with pytest.raises(ValueError):
        svc.family_request(client, day, "09:30")
    svc.family_cancel(sid, client)
    assert st.shift(sid)["status"] == "cancelled" and st.job(job)["status"] == "closed"
    assert all(o["status"] != "sent" for o in st.offers(job))


def test_online_caregivers_are_real_people_so_the_simulator_stays_quiet():
    st, svc, _ = setup(mode="auto", engine="rules", sim=CaregiverSimulator("o"))
    for c in st.ref["caregivers"]:
        st.set_online(c["id"], True)
    sh = future_shift_of(st)
    job = svc.app_cancel(sh["caregiver_id"], sh["id"], "")
    assert st.offers(job) and not svc.sim.pending
    cg = st.offers(job)[0]["caregiver_id"]
    svc.respond_offer(cg, True)
    assert st.job(job)["status"] == "filled" and st.shift(sh["id"])["caregiver_id"] == cg

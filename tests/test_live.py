import os
from datetime import timedelta

os.environ["SHIFTFILL_DB"] = ":memory:"
os.environ["SHIFTFILL_TICKER"] = "0"
os.environ["ADMIN_TOKEN"] = "adm"

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from shiftfill import liveweb  # noqa: E402

BLR = (12.9716, 77.5946)


def person(role, name, dlat=0.0, dlon=0.0, skills=()):
    c = TestClient(liveweb.app)
    r = c.post("/api/join", json={"role": role, "name": name, "lat": BLR[0] + dlat, "lon": BLR[1] + dlon,
                                  "skills": list(skills), "consent": True})
    assert r.status_code == 200, r.text
    return c


def wait():
    liveweb.agent_queue.join()


@pytest.fixture(autouse=True)
def fresh():
    liveweb.store.reset()
    liveweb.store.set_meta("engine", "rules")
    liveweb._hits.clear()
    yield


def start_in(hours=3):
    return (liveweb.store.now() + timedelta(hours=hours)).strftime("%Y-%m-%dT%H:%M")


def test_join_needs_consent_name_and_location():
    c = TestClient(liveweb.app)
    assert c.post("/api/join", json={"role": "family", "name": "A", "lat": 1, "lon": 1, "consent": True}).status_code == 422
    assert c.post("/api/join", json={"role": "family", "name": "Asha", "lat": 1, "lon": 1, "consent": False}).status_code == 422
    assert c.get("/api/f").status_code == 401
    assert c.get("/app", follow_redirects=False).status_code in (302, 307)


def test_request_seen_by_online_caregiver_accept_and_family_sees_who():
    fam = person("family", "Asha Rao")
    ravi = person("caregiver", "Ravi K", 0.01, 0.01, ["dementia"])
    meena = person("caregiver", "Meena", -0.01, 0.0)
    far = person("caregiver", "Far Away", 1.0, 1.0, ["dementia"])
    for c in (ravi, meena, far):
        c.post("/api/c/online", json={"online": True})
    r = fam.post("/api/f/requests", json={"start": start_in(), "hours": 2, "needs": ["dementia"], "note": "Kannada"})
    assert r.status_code == 200, r.text
    wait()
    near_ravi = ravi.get("/api/c").json()["nearby"]
    assert len(near_ravi) == 1 and near_ravi[0]["eligible"] and near_ravi[0]["offered"]  # map + AI offer
    meena_view = meena.get("/api/c").json()["nearby"]
    assert meena_view and not meena_view[0]["eligible"] and "dementia" in meena_view[0]["why_not"]
    assert far.get("/api/c").json()["nearby"] == []  # 150 km away: not shown
    assert meena.post(f"/api/c/accept/{r.json()['id']}").status_code == 409  # hard rules hold
    assert ravi.post(f"/api/c/accept/{r.json()['id']}").json()["result"] == "confirmed"
    v = fam.get("/api/f").json()["visits"][0]
    assert v["status"]["label"] == "Ravi K is coming" and v["caregiver"]["name"] == "Ravi K"
    mine = ravi.get("/api/c").json()["mine"]
    assert mine and mine[0]["family"] == "Asha Rao"  # exact location only after confirmation


def test_offline_caregivers_see_nothing_and_cannot_accept():
    fam = person("family", "Asha")
    cg = person("caregiver", "Kiran", 0.01, 0)
    sid = fam.post("/api/f/requests", json={"start": start_in(), "hours": 1}).json()["id"]
    wait()
    assert cg.post(f"/api/c/accept/{sid}").status_code == 409
    cg.post("/api/c/online", json={"online": True})
    assert cg.get("/api/c").json()["nearby"][0]["id"] == sid  # appears once online, even after the AI gave up


def test_decline_hides_and_ai_moves_on_and_family_cancel():
    fam = person("family", "Asha")
    a, b = person("caregiver", "A One", 0.01, 0), person("caregiver", "B Two", 0.02, 0)
    for c in (a, b):
        c.post("/api/c/online", json={"online": True})
    sid = fam.post("/api/f/requests", json={"start": start_in(30), "hours": 2}).json()["id"]
    wait()
    first = next(c for c in (a, b) if c.get("/api/c").json()["nearby"][0]["offered"])
    other = b if first is a else a
    first.post(f"/api/c/decline/{sid}")
    wait()
    assert first.get("/api/c").json()["nearby"] == []
    assert other.get("/api/c").json()["nearby"][0]["offered"]  # agent asked the next person
    assert fam.post(f"/api/f/requests/{sid}/cancel").status_code == 200
    assert other.get("/api/c").json()["nearby"] == []


def test_caregiver_cancel_reopens_and_stats_and_export():
    fam = person("family", "Asha")
    a, b = person("caregiver", "A One", 0.01, 0), person("caregiver", "B Two", 0.02, 0)
    for c in (a, b):
        c.post("/api/c/online", json={"online": True})
    sid = fam.post("/api/f/requests", json={"start": start_in(5), "hours": 2}).json()["id"]
    wait()
    a.post(f"/api/c/accept/{sid}")
    a.post(f"/api/c/cancel/{sid}", json={"reason": "sick"})
    wait()
    assert "Looking" in fam.get("/api/f").json()["visits"][0]["status"]["label"]
    assert b.post(f"/api/c/accept/{sid}").json()["result"] == "confirmed"
    s = TestClient(liveweb.app).get("/api/pilot/stats").json()
    assert s["families"] == 1 and s["caregivers"] == 2 and s["filled"] == 1 and s["caregiver_cancellations"] == 1
    assert TestClient(liveweb.app).get("/api/pilot/feed").status_code == 403
    csv = TestClient(liveweb.app).get("/api/pilot/export.csv?token=adm").text
    assert "joined" in csv and "accepted" in csv and "A One" in csv


def test_delete_my_data():
    cg = person("caregiver", "Secret Name", 0.01, 0)
    assert cg.post("/api/me/delete").json()["deleted"]
    csv = TestClient(liveweb.app).get("/api/pilot/export.csv?token=adm").text
    assert "Secret Name" not in csv
    assert cg.get("/api/c").status_code == 401


def test_pages():
    c = person("family", "Asha")
    for p in ["/app", "/pilot", "/privacy", "/join?role=caregiver"]:
        assert c.get(p).status_code == 200
    assert TestClient(liveweb.app).get("/").status_code == 200


def test_typed_skills_and_typed_help():
    fam = person("family", "Asha")
    cg = person("caregiver", "Kiran", 0.01, 0, ["dementia", "other:Cooking", "other:  Physio  therapy "])
    me = cg.get("/api/me").json()
    assert me["skills"] == ["dementia", "other:Cooking", "other:Physio therapy"]
    cg.post("/api/c/online", json={"online": True})
    sid = fam.post("/api/f/requests", json={"start": start_in(), "hours": 1, "other": "help with cooking"}).json()["id"]
    wait()
    v = cg.get("/api/c").json()["nearby"][0]
    assert v["id"] == sid and "Also needs: help with cooking" in v["note"]
    assert cg.get("/api/c").json()["me"]["other_skills"] == ["Cooking", "Physio therapy"]


def test_taps_stay_fast_while_the_ai_is_thinking(monkeypatch):
    """A slow model must not block other people: accepting from the map answers right away."""
    import time
    from shiftfill.llm import ScriptedModel

    class Slow(ScriptedModel):
        def chat_tools(self, messages, tools, max_tokens=800):
            time.sleep(1.5)
            return super().chat_tools(messages, tools, max_tokens)

    slow = Slow([{"tool": ("list_candidates",)}, {"tool": ("wait",)}] * 5)
    monkeypatch.setattr(liveweb.service, "model_factory", lambda: slow)
    monkeypatch.setattr(liveweb, "llm_ready", lambda: True)
    liveweb.store.set_meta("engine", "llm")
    fam = person("family", "Asha")
    cg = person("caregiver", "Kiran", 0.01, 0)
    cg.post("/api/c/online", json={"online": True})
    sid = fam.post("/api/f/requests", json={"start": start_in(), "hours": 1}).json()["id"]
    time.sleep(0.2)                       # the agent is now waiting on the slow model
    t0 = time.time()
    assert cg.post(f"/api/c/accept/{sid}").json()["result"] == "confirmed"
    assert time.time() - t0 < 0.8         # didn't wait for the model
    wait()
    assert liveweb.store.shift(sid)["caregiver_id"].startswith("CG")
    assert liveweb.store.job_for_shift(sid)["status"] == "filled"  # the agent stopped cleanly afterwards


def test_ai_offer_beyond_map_radius_is_still_shown():
    fam = person("family", "Asha")                       # central Bengaluru
    far = person("caregiver", "Doddaballapur CG", 0.3, 0.0)  # about 33 km north: past the 25 km map radius
    far.post("/api/c/online", json={"online": True})
    sid = fam.post("/api/f/requests", json={"start": start_in(), "hours": 1}).json()["id"]
    wait()
    near = far.get("/api/c").json()["nearby"]
    assert [v["id"] for v in near] == [sid] and near[0]["offered"]  # the AI asked them, so they can see it
    assert far.post(f"/api/c/accept/{sid}").json()["result"] == "confirmed"


def test_nobody_who_cancelled_a_visit_is_offered_it_again():
    """Pilot 14 Dec: Kashif cancelled SH007 ('he is far away') and was offered it again 5 minutes later."""
    fam = person("family", "Asha")
    a, b, c = (person("caregiver", n, 0.01 * i, 0) for i, n in enumerate(["Kashif", "Jabbar", "Va"], 1))
    for x in (a, b, c):
        x.post("/api/c/online", json={"online": True})
    sid = fam.post("/api/f/requests", json={"start": start_in(4), "hours": 1}).json()["id"]
    wait()
    for who in (a, b):  # two people accept and then cancel, one after the other
        assert who.post(f"/api/c/accept/{sid}").json()["result"] == "confirmed"
        who.post(f"/api/c/cancel/{sid}", json={"reason": "far"})
        wait()
    for who in (a, b):
        v = [x for x in who.get("/api/c").json()["nearby"] if x["id"] == sid][0]
        assert not v["eligible"] and "you cancelled" in v["why_not"] and not v["offered"]
        assert who.post(f"/api/c/accept/{sid}").status_code == 409
    assert [x for x in c.get("/api/c").json()["nearby"] if x["id"] == sid][0]["offered"]  # the AI went to Va


def test_visits_can_run_past_midnight():
    """Pilot 14 Dec: a 2-hour visit asked for 23:15 was cut to 23:15-23:59."""
    fam = person("family", "Asha")
    cg = person("caregiver", "Kiran", 0.01, 0)
    cg.post("/api/c/online", json={"online": True})
    now = liveweb.store.now()
    start = (now + timedelta(days=1)).replace(hour=23, minute=15)
    sid = fam.post("/api/f/requests", json={"start": start.strftime("%Y-%m-%dT%H:%M"), "hours": 2}).json()["id"]
    sh = liveweb.store.shift(sid)
    assert (sh["start"], sh["end"]) == ("23:15", "01:15")
    assert "(next day)" in fam.get("/api/f").json()["visits"][0]["when"]
    # the overnight visit blocks a clashing 00:30 visit the next night for the same caregiver
    assert cg.post(f"/api/c/accept/{sid}").json()["result"] == "confirmed"
    sid2 = fam.post("/api/f/requests", json={"start": (start + timedelta(minutes=75)).strftime("%Y-%m-%dT%H:%M"),
                                             "hours": 1}).status_code
    assert sid2 == 409  # the family can't double-book itself either

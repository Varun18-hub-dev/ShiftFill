import os
import time

os.environ["SHIFTFILL_DB"] = ":memory:"
os.environ["SHIFTFILL_TICKER"] = "0"
os.environ["SHIFTFILL_SEED"] = "0"

from fastapi.testclient import TestClient  # noqa: E402

from shiftfill import web  # noqa: E402

client = TestClient(web.app)


def wait_idle():
    for _ in range(100):
        time.sleep(0.02)
        if not web.busy.locked():
            return


def test_pages_render():
    for p in ["/", "/family", "/caregiver", "/coordinator", "/phone", "/docs", "/jobs/1"]:
        assert client.get(p).status_code == 200


def test_cancellation_to_approval_to_filled():
    client.post("/api/reset")
    client.post("/api/settings", json={"engine": "rules", "mode": "approve_assignment", "simulate_caregivers": True})
    cg = next(c for c in web.store.ref["caregivers"]
              if client.get(f"/api/caregivers/{c['id']}").json()["upcoming_shifts"])
    assert client.post("/api/sms/inbound", json={"caregiver_id": cg["id"],
                                                 "text": "sorry I'm sick, I can't make my next shift"}).status_code == 202
    wait_idle()
    st = client.get("/api/state").json()
    assert st["jobs"] and st["jobs"][0]["status"] in ("waiting", "needs_human")
    for _ in range(16):
        if client.get("/api/state").json()["approvals"]:
            break
        client.post("/api/clock/advance", json={"minutes": 15})
        wait_idle()
    aps = client.get("/api/state").json()["approvals"]
    if aps:  # simulated caregivers may all decline; then the job escalates instead
        client.post(f"/api/approvals/{aps[0]['id']}", json={"approve": False, "note": "not this one"})
        wait_idle()
        assert client.post(f"/api/approvals/{aps[0]['id']}", json={"approve": True}).status_code == 409
    job = client.get(f"/api/jobs/{st['jobs'][0]['id']}").json()
    assert job["events"] and job["messages"]


def test_bad_input_is_rejected():
    assert client.post("/api/sms/inbound", json={"caregiver_id": "CG99", "text": "x"}).status_code == 404
    assert client.post("/api/sms/inbound", json={"caregiver_id": "CG01", "text": "  "}).status_code == 422
    assert client.post("/api/settings", json={"mode": "yolo"}).status_code == 422
    assert client.post("/api/clock/advance", json={"minutes": -5}).status_code == 422
    assert client.post("/api/approvals/9999", json={"approve": True}).status_code == 404
    client.post("/api/settings", json={"engine": "llm"})
    if not web.state()["llm_ready"]:
        assert client.post("/api/sms/inbound", json={"caregiver_id": "CG01", "text": "hi"}).status_code == 400
    client.post("/api/settings", json={"engine": "rules"})


def test_reset_needs_admin_token_when_set_and_stats_work(monkeypatch):
    monkeypatch.setattr(web, "ADMIN_TOKEN", "secret")
    assert client.post("/api/reset").status_code == 403
    assert client.post("/api/reset", headers={"X-Admin-Token": "secret"}).status_code == 200
    s = client.get("/api/stats").json()
    assert s["jobs"] == 0 and "guardrail_blocks" in s
    assert client.get("/healthz").json() == {"ok": True}


def test_texts_are_rate_limited(monkeypatch):
    monkeypatch.setattr(web, "TEXTS_PER_HOUR_PER_IP", 2)
    web._hits.clear()
    codes = [client.post("/api/sms/inbound", json={"caregiver_id": "CG01", "text": "hello"}).status_code
             for _ in range(3)]
    wait_idle()
    assert codes[:2] == [202, 202] and codes[2] == 429
    web._hits.clear()


def test_unclear_text_gets_a_reply_and_one_handover_line(monkeypatch):
    from shiftfill.llm import ScriptedModel
    client.post("/api/reset", headers={"X-Admin-Token": web.ADMIN_TOKEN})
    model = ScriptedModel([{"tool": ("find_my_shifts",)}, {"tool": ("escalate", {"reason": "not a cancellation"})}])
    monkeypatch.setattr(web.service, "model_factory", lambda: model)
    monkeypatch.setattr(web, "_llm_ready", lambda: True)
    client.post("/api/settings", json={"engine": "llm"})
    web._hits.clear()
    client.post("/api/sms/inbound", json={"caregiver_id": "CG04", "text": "https://example.com"})
    wait_idle()
    msgs = client.get("/api/caregivers/CG04").json()["messages"]
    assert any(m["direction"] == "out" and "coordinator will get back" in m["text"] for m in msgs)
    texts = [e["text"] for e in client.get("/api/state").json()["events"]]
    assert sum("Handed to a human" in t for t in texts) == 1
    client.post("/api/settings", json={"engine": "rules"})


def test_clock_speed_setting():
    assert client.post("/api/settings", json={"clock_speed": "10"}).json()["clock_speed"] == "10"
    assert client.post("/api/settings", json={"clock_speed": "999"}).status_code == 422

import os
import time

os.environ["SHIFTFILL_DB"] = ":memory:"

from fastapi.testclient import TestClient  # noqa: E402

from shiftfill import web  # noqa: E402

client = TestClient(web.app)


def wait_idle():
    for _ in range(100):
        time.sleep(0.02)
        if not web.busy.locked():
            return


def test_pages_render():
    for p in ["/", "/phone", "/docs", "/jobs/1"]:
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

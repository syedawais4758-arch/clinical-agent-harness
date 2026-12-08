import time

from fastapi.testclient import TestClient

from harness.agents.policies import NaiveRulePolicy
from harness.agents.runtime import Harness
from harness.api import main
from harness.core.events import EventStore


def test_run_lifecycle(store, cases, policy):
    main.set_harness(Harness(store, policy, NaiveRulePolicy(), EventStore()))
    c = TestClient(main.app)
    case = cases[0]
    rid = c.post("/v1/runs", json={"patient": case.patient_ref, "as_of": case.as_of}).json()["run_id"]
    for _ in range(50):
        st = c.get(f"/v1/runs/{rid}").json()
        if st["status"] != "running":
            break
        time.sleep(0.05)
    assert st["status"] == "awaiting_approval" and st["decision"] == case.gold_decision
    assert c.get(f"/v1/runs/{rid}/audit").json()["chain_intact"]
    assert c.post(f"/v1/runs/{rid}/approve", json={"reviewer": "rn.lee"}).json()["status"] == "submitted"
    assert c.post(f"/v1/runs/{rid}/approve", json={"reviewer": "rn.lee"}).status_code == 409
    assert any(e["type"] == "determination_submitted" for e in c.get(f"/v1/runs/{rid}/events").json())
    assert c.post("/v1/runs", json={"patient": "Patient/nope", "as_of": "2026-11-01"}).status_code == 404
    assert c.post("/v1/runs", json={"patient": "bad", "as_of": "2026-11-01"}).status_code == 422
    assert "manifest_hash" in c.get("/v1/manifest").json()

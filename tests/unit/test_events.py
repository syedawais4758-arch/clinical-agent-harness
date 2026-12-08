from harness.core.events import EventStore
from harness.core.state import fold


def test_hash_chain_detects_tampering(tmp_path):
    es = EventStore(tmp_path / "e.db")
    rid = es.new_run("Patient/x", "p", "m")
    es.append(rid, "run_started", {"patient": "Patient/x", "policy_id": "p", "as_of": "2026-11-01", "criteria": ["a"]})
    es.append(rid, "criterion_closed", {"criterion": "a", "status": "met", "cited": ["Condition/1"]})
    assert es.verify_chain(rid) == (True, None)
    es.db.execute("UPDATE events SET payload=? WHERE run_id=? AND seq=1",
                  ('{"criterion":"a","status":"not_met","cited":[]}', rid))
    assert es.verify_chain(rid) == (False, 1)


def test_fold_is_pure_and_replayable():
    es = EventStore()
    rid = es.new_run("Patient/x", "p", "m")
    es.append(rid, "run_started", {"patient": "Patient/x", "policy_id": "p", "as_of": "2026-11-01", "criteria": ["a", "b"]})
    es.append(rid, "assessment_rejected", {"criterion": "a", "status": "met", "reason": "x"})
    es.append(rid, "criterion_closed", {"criterion": "a", "status": "not_met", "cited": []})
    s1, s2 = fold(es.events(rid)), fold(es.events(rid))
    assert s1 == s2 and s1.current_criterion == "b" and s1.attempts == {"a": 1} and s1.verifier_rejections == 1

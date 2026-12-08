import pytest

from harness.agents.policies import NaiveRulePolicy
from harness.agents.runtime import Harness, HarnessConfig
from harness.bench.run import evaluate
from harness.core.events import EventStore


def test_verifier_turns_naive_agent_safe(store, cases, policy):
    on = evaluate(NaiveRulePolicy(), cases, HarnessConfig(verifier_enabled=True), store, policy)
    off = evaluate(NaiveRulePolicy(), cases, HarnessConfig(verifier_enabled=False), store, policy)
    assert on["metrics"]["correct"] == 1.0 and on["metrics"]["unsafe_approval"] == 0.0
    assert off["metrics"]["unsafe_approval"] > 0.3
    assert on["all_chains_verified"]


def test_crash_and_resume_without_repeating_tool_calls(store, cases, policy):
    ev = EventStore()
    h = Harness(store, policy, NaiveRulePolicy(), ev)
    calls = {"n": 0}
    real = h.tools.execute

    def flaky(*a, **k):
        calls["n"] += 1
        if calls["n"] == 4:
            raise ConnectionError("FHIR server timeout")
        return real(*a, **k)

    h.tools.execute = flaky
    rid = h.start(cases[0].patient_ref, cases[0].as_of)
    with pytest.raises(ConnectionError):
        h.run(rid)
    before = {e.payload["key"] for e in ev.events(rid) if e.type == "tool_result"}
    h.tools.execute = real
    st = h.run(rid)          # resume from the event log
    keys = [e.payload["key"] for e in ev.events(rid) if e.type == "tool_result"]
    assert st.status == "awaiting_approval" and st.decision == cases[0].gold_decision
    assert len(keys) == len(set(keys)) and before <= set(keys)


def test_human_gate(store, cases, policy):
    h = Harness(store, policy, NaiveRulePolicy(), EventStore())
    rid = h.start(cases[1].patient_ref, cases[1].as_of)
    st = h.run(rid)
    assert st.status == "awaiting_approval"
    st = h.approve(rid, "rn.jones")
    assert st.status == "submitted"
    with pytest.raises(RuntimeError):
        h.approve(rid, "rn.jones")


def test_manifest_changes_with_config(store, policy):
    a = Harness(store, policy, NaiveRulePolicy(), EventStore(), HarnessConfig(verifier_enabled=True)).manifest()
    b = Harness(store, policy, NaiveRulePolicy(), EventStore(), HarnessConfig(verifier_enabled=False)).manifest()
    assert a["manifest_hash"] != b["manifest_hash"]


def test_escalation_pends_instead_of_denying(store, cases, policy):
    class Stubborn(NaiveRulePolicy):
        name = "stubborn"

        def choose(self, context, candidates):
            ch = super().choose(context, candidates)
            met = [c for c in candidates if c.status == "met"]
            if met:
                ch.action = met[0]
            return ch

    c = next(x for x in cases if x.scenario == "trap_old_pt")
    h = Harness(store, policy, Stubborn(), EventStore(), HarnessConfig(max_attempts=2))
    st = h.run(h.start(c.patient_ref, c.as_of))
    assert "req_conservative_pt" in st.escalations and st.decision == "pend"

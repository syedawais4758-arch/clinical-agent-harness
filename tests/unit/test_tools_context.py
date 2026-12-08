import pytest

from harness.core.context import ContextAssembler
from harness.core.state import RunState
from harness.core.tools import ToolRegistry, scopes_for


def test_scopes_minimum_necessary(policy):
    s = scopes_for(policy)
    assert "patient/Condition.read" in s and "patient/Observation.read" not in s


def test_out_of_scope_tool_denied(store, cases, policy):
    reg = ToolRegistry(store)
    with pytest.raises(PermissionError, match="scope"):
        reg.execute("search_observation", {}, cases[0].patient_ref, scopes_for(policy))
    with pytest.raises(PermissionError, match="unknown tool"):
        reg.execute("delete_patient", {}, cases[0].patient_ref, scopes_for(policy))


def test_views_are_minimal(store, cases, policy):
    refs, views = ToolRegistry(store).execute("search_condition", {}, cases[0].patient_ref, scopes_for(policy))
    assert refs and all(set(v) <= {"type", "code", "display", "date", "verification", "clinical", "period"} for v in views.values())


def test_call_key_stable():
    assert ToolRegistry.call_key("t", {"a": 1, "b": 2}) == ToolRegistry.call_key("t", {"b": 2, "a": 1})


def test_context_budget_evicts_low_priority_first(policy):
    st = RunState(run_id="r", patient="Patient/p", as_of="2026-11-01", status="running",
                  criteria_order=[c.id for c in policy.criteria])
    for i in range(60):
        st.evidence[f"Procedure/{i}"] = {"type": "Procedure", "code": "99213", "display": "office visit " * 3, "date": "2026-01-01"}
    st.evidence["Condition/g"] = {"type": "Condition", "code": "G83.4", "display": "Cauda equina", "date": "2026-10-01",
                                  "verification": "refuted", "clinical": "active"}
    small = ContextAssembler(policy, budget_tokens=200).build(st)
    assert small.tokens <= 200 and small.evicted > 0
    assert "Condition/g" in small.text and "CURRENT CRITERION" in small.text

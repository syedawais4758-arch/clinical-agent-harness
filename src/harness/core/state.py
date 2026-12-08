"""Run state as a pure fold over the event log."""
from __future__ import annotations

from dataclasses import dataclass, field

from .events import Event

TERMINAL = {"submitted", "rejected_by_human", "failed"}


@dataclass
class RunState:
    run_id: str = ""
    patient: str = ""
    policy_id: str = ""
    as_of: str = ""
    status: str = "new"   # running | awaiting_approval | submitted | rejected_by_human | failed
    criteria_order: list[str] = field(default_factory=list)
    criteria_status: dict[str, str] = field(default_factory=dict)       # closed criteria
    criteria_citations: dict[str, list[str]] = field(default_factory=dict)
    attempts: dict[str, int] = field(default_factory=dict)
    feedback: dict[str, list[str]] = field(default_factory=dict)
    searched: dict[str, list[str]] = field(default_factory=dict)        # criterion -> tool-call keys
    evidence: dict[str, dict] = field(default_factory=dict)             # resource ref -> compact view
    completed_calls: dict[str, list[str]] = field(default_factory=dict)  # idempotency key -> refs
    decision: str | None = None
    tool_calls: int = 0
    access_denials: int = 0
    verifier_rejections: int = 0
    escalations: list[str] = field(default_factory=list)
    steps: int = 0

    @property
    def current_criterion(self) -> str | None:
        return next((c for c in self.criteria_order if c not in self.criteria_status), None)


def fold(events: list[Event]) -> RunState:
    s = RunState()
    for e in events:
        p = e.payload
        if e.type == "run_started":
            s.run_id, s.patient, s.policy_id, s.as_of = e.run_id, p["patient"], p["policy_id"], p["as_of"]
            s.criteria_order = p["criteria"]
            s.status = "running"
        elif e.type == "action_selected":
            s.steps += 1
        elif e.type == "tool_result":
            s.tool_calls += 1
            s.completed_calls[p["key"]] = p["refs"]
            for ref, view in p["views"].items():
                s.evidence[ref] = view
            if p.get("criterion"):
                s.searched.setdefault(p["criterion"], []).append(p["key"])
        elif e.type == "access_denied":
            s.access_denials += 1
        elif e.type == "assessment_rejected":
            s.verifier_rejections += 1
            s.attempts[p["criterion"]] = s.attempts.get(p["criterion"], 0) + 1
            s.feedback.setdefault(p["criterion"], []).append(p["reason"])
        elif e.type == "criterion_closed":
            s.criteria_status[p["criterion"]] = p["status"]
            s.criteria_citations[p["criterion"]] = p["cited"]
            if p.get("escalated"):
                s.escalations.append(p["criterion"])
        elif e.type == "decision_proposed":
            s.decision = p["decision"]
            s.status = "awaiting_approval"
        elif e.type == "approval_granted":
            s.status = "approved"
        elif e.type == "approval_denied":
            s.status = "rejected_by_human"
        elif e.type == "determination_submitted":
            s.status = "submitted"
        elif e.type == "run_failed":
            s.status = "failed"
    return s

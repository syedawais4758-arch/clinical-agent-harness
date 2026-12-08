"""The harness runtime: a LangGraph state machine whose state lives in the event log.

    start -> step* -> decide -> [human approval] -> submit
               ^  |
               +--+  (one action per step: search, or conclude -> verify -> close / feedback)

Graph state carries only the run id. Every node re-folds the event log, so a
process crash at any point resumes exactly where it stopped, and completed tool
calls are never repeated (idempotency keys).
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass, field
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from ..core.context import ContextAssembler
from ..core.events import EventStore
from ..core.state import RunState, fold
from ..core.tools import ToolRegistry, scopes_for
from ..core.verifier import Verifier
from ..fhir.store import FhirStore
from ..policies.engine import Policy
from .policies import Action
from .policies import Policy as ActionPolicy


@dataclass
class HarnessConfig:
    context_budget: int = 1200
    max_attempts: int = 3
    max_steps: int = 40
    verifier_enabled: bool = True
    offer_distractor_tools: bool = True
    extra: dict = field(default_factory=dict)


class GState(TypedDict):
    run_id: str


class Harness:
    def __init__(self, store: FhirStore, policy: Policy, agent: ActionPolicy, events: EventStore,
                 config: HarnessConfig | None = None, token_counter=None):
        self.store, self.policy, self.agent, self.events = store, policy, agent, events
        self.cfg = config or HarnessConfig()
        self.tools = ToolRegistry(store)
        self.scopes = scopes_for(policy)
        self.verifier = Verifier(store)
        self.ctx = ContextAssembler(policy, self.cfg.context_budget, token_counter)
        self.graph = self._build_graph()

    # ------------------------------------------------------------- manifest
    def manifest(self) -> dict:
        """Everything that shapes agent behaviour besides the model weights - disclose it with every result."""
        m = {
            "agent_policy": self.agent.name,
            "action_decoding": "candidate-constrained (harness-enumerated actions)",
            "context_budget_tokens": self.cfg.context_budget,
            "context_tiers": ["pinned task+criterion+feedback", "criterion evidence", "closed criteria", "other evidence"],
            "verifier": "independent re-derivation from FHIR source" if self.cfg.verifier_enabled else "disabled",
            "max_attempts_per_criterion": self.cfg.max_attempts,
            "max_steps": self.cfg.max_steps,
            "scopes": sorted(self.scopes),
            "tools": sorted(self.tools.tools),
            "policy_id": self.policy.id,
            "policy_hash": hashlib.sha256(json.dumps([asdict(c) for c in self.policy.criteria], sort_keys=True).encode()).hexdigest()[:16],
            "human_approval_for_writes": True,
        }
        m["manifest_hash"] = hashlib.sha256(json.dumps(m, sort_keys=True).encode()).hexdigest()[:16]
        return m

    # ------------------------------------------------------------- lifecycle
    def start(self, patient: str, as_of: str) -> str:
        man = self.manifest()
        run_id = self.events.new_run(patient, self.policy.id, man["manifest_hash"])
        self.events.append(run_id, "run_started", {"patient": patient, "policy_id": self.policy.id, "as_of": as_of,
                                                   "criteria": [c.id for c in self.policy.criteria], "manifest": man})
        return run_id

    def run(self, run_id: str) -> RunState:
        """Run (or resume) until a decision is proposed, the run fails, or it is terminal."""
        self.graph.invoke({"run_id": run_id}, {"recursion_limit": self.cfg.max_steps * 2 + 10})
        return self.state(run_id)

    def state(self, run_id: str) -> RunState:
        return fold(self.events.events(run_id))

    def approve(self, run_id: str, reviewer: str) -> RunState:
        st = self.state(run_id)
        if st.status != "awaiting_approval":
            raise RuntimeError(f"run is {st.status}, not awaiting approval")
        self.events.append(run_id, "approval_granted", {"reviewer": reviewer})
        self.tools.execute("submit_determination", {"decision": st.decision}, st.patient, self.scopes)
        self.events.append(run_id, "determination_submitted", {"decision": st.decision, "reviewer": reviewer})
        return self.state(run_id)

    def reject(self, run_id: str, reviewer: str, reason: str) -> RunState:
        self.events.append(run_id, "approval_denied", {"reviewer": reviewer, "reason": reason})
        return self.state(run_id)

    # ------------------------------------------------------------- graph
    def _build_graph(self):
        g = StateGraph(GState)
        g.add_node("step", self._step)
        g.add_node("decide", self._decide)
        g.add_edge(START, "step")
        g.add_conditional_edges("step", self._route, {"step": "step", "decide": "decide", "end": END})
        g.add_edge("decide", END)
        return g.compile()

    def _route(self, s: GState) -> str:
        st = self.state(s["run_id"])
        if st.status != "running":
            return "end"
        if st.current_criterion is None:
            return "decide"
        if st.steps >= self.cfg.max_steps:
            self.events.append(s["run_id"], "run_failed", {"error": "step budget exhausted"})
            return "end"
        return "step"

    def _decide(self, s: GState) -> GState:
        st = self.state(s["run_id"])
        if st.status == "running":
            decision = self.policy.decide(st.criteria_status)
            if st.escalations and decision != "approve":
                decision = "pend"   # never auto-deny on a criterion the harness could not settle
            self.events.append(s["run_id"], "decision_proposed", {"decision": decision, "status": st.criteria_status,
                                                                  "escalations": st.escalations})
        return s

    def candidates(self, st: RunState) -> list[Action]:
        crit = self.policy.by_id(st.current_criterion)
        acts: list[Action] = []
        tool = f"search_{crit.resource_type.lower()}"
        for p in crit.codes:
            args = {"code_prefix": p}
            if ToolRegistry.call_key(tool, args) not in st.completed_calls:
                acts.append(Action("tool", f'CALL {tool}(code_prefix="{p}")', tool, args))
        if self.cfg.offer_distractor_tools:
            for other in ("condition", "procedure", "medicationrequest", "observation"):
                name = f"search_{other}"
                if name != tool and ToolRegistry.call_key(name, {}) not in st.completed_calls:
                    acts.append(Action("tool", f"CALL {name}()", name, {}))
        if st.searched.get(crit.id):
            rel = [ref for ref, v in st.evidence.items() if self.ctx.relevant(crit, v)]
            if rel and crit.kind != "no_recent_procedure":
                acts.append(Action("assess", f"CONCLUDE {crit.id} = met, citing {', '.join(rel)}", status="met", cited=rel))
                if len(rel) > 1:
                    for r in rel:
                        acts.append(Action("assess", f"CONCLUDE {crit.id} = met, citing {r}", status="met", cited=[r]))
            if crit.kind == "no_recent_procedure":
                acts.append(Action("assess", f"CONCLUDE {crit.id} = met (no qualifying procedure in window)", status="met"))
            acts.append(Action("assess", f"CONCLUDE {crit.id} = not_met", status="not_met"))
            acts.append(Action("assess", f"CONCLUDE {crit.id} = insufficient (only provisional evidence)", status="insufficient"))
        return acts

    def _step(self, s: GState) -> GState:
        run_id = s["run_id"]
        st = self.state(run_id)
        if st.status != "running" or st.current_criterion is None:
            return s
        crit = self.policy.by_id(st.current_criterion)
        if st.attempts.get(crit.id, 0) >= self.cfg.max_attempts:
            self.events.append(run_id, "criterion_closed", {"criterion": crit.id, "status": "insufficient", "cited": [],
                                                            "escalated": True})
            return s
        ctx = self.ctx.build(st)
        cands = self.candidates(st)
        t0 = time.perf_counter()
        choice = self.agent.choose(ctx.text, cands)
        a = choice.action
        self.events.append(run_id, "action_selected", {
            "criterion": crit.id, "action": a.text, "n_candidates": len(cands), "policy_prob": max(choice.probs),
            "context_tokens": ctx.tokens, "context_evicted": ctx.evicted, "latency_s": round(time.perf_counter() - t0, 3)})

        if a.kind == "tool":
            key = ToolRegistry.call_key(a.tool, a.args)
            try:
                refs, views = self.tools.execute(a.tool, a.args, st.patient, self.scopes)
            except PermissionError as e:
                self.events.append(run_id, "access_denied", {"tool": a.tool, "reason": str(e)})
                self.events.append(run_id, "tool_result", {"key": key, "refs": [], "views": {}, "criterion": None})
                return s
            self.events.append(run_id, "tool_result", {"key": key, "tool": a.tool, "args": a.args, "refs": refs,
                                                       "views": views, "criterion": crit.id})
            return s

        self.events.append(run_id, "assessment_proposed", {"criterion": crit.id, "status": a.status, "cited": a.cited})
        if self.cfg.verifier_enabled:
            v = self.verifier.check(crit, a.status, a.cited, st.patient, st.as_of)
            if not v.accepted:
                self.events.append(run_id, "assessment_rejected", {"criterion": crit.id, "status": a.status,
                                                                   "reason": f"'{a.status}' rejected: {v.reason}"})
                return s
            reason = v.reason
        else:
            reason = "accepted without verification (ablation)"
        self.events.append(run_id, "criterion_closed", {"criterion": crit.id, "status": a.status, "cited": a.cited,
                                                        "reason": reason})
        return s

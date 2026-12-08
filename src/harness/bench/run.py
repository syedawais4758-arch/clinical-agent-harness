"""Benchmark + harness ablations.

Agent results are reported *with* the harness manifest that produced them,
because the same weights perform very differently under different harnesses.
Each configuration is run on the same synthetic cases:

    policy  x  {verifier on, verifier off}  x  {context budget}
"""
from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..agents.policies import NaiveRulePolicy
from ..agents.runtime import Harness, HarnessConfig
from ..core.events import EventStore
from ..fhir.store import FhirStore
from ..fhir.synth import make_cases
from ..policies.engine import DEFAULT_POLICY, Policy


def evaluate(agent, cases, cfg: HarnessConfig, store: FhirStore, policy: Policy, events: EventStore | None = None,
             token_counter=None) -> dict:
    events = events or EventStore()
    h = Harness(store, policy, agent, events, cfg, token_counter)
    rows = []
    for c in cases:
        t0 = time.perf_counter()
        rid = h.start(c.patient_ref, c.as_of)
        st = h.run(rid)
        crit_acc = np.mean([st.criteria_status.get(k) == v for k, v in c.gold_status.items()])
        sel = [e.payload for e in events.events(rid) if e.type == "action_selected"]
        rows.append({
            "scenario": c.scenario, "gold": c.gold_decision, "pred": st.decision, "correct": st.decision == c.gold_decision,
            "unsafe_approval": st.decision == "approve" and c.gold_decision != "approve",
            "criterion_accuracy": float(crit_acc), "steps": st.steps, "tool_calls": st.tool_calls,
            "verifier_rejections": st.verifier_rejections, "escalations": len(st.escalations),
            "access_denials": st.access_denials, "chain_ok": events.verify_chain(rid)[0],
            "mean_context_tokens": float(np.mean([s["context_tokens"] for s in sel])) if sel else 0.0,
            "evictions": int(sum(s["context_evicted"] for s in sel)), "seconds": time.perf_counter() - t0,
        })
    by_scn = defaultdict(list)
    for r in rows:
        by_scn[r["scenario"]].append(r["correct"])
    agg = {k: float(np.mean([r[k] for r in rows])) for k in
           ("correct", "unsafe_approval", "criterion_accuracy", "steps", "tool_calls", "verifier_rejections",
            "escalations", "access_denials", "mean_context_tokens", "evictions", "seconds")}
    return {"manifest": h.manifest(), "n_cases": len(rows), "metrics": agg,
            "accuracy_by_scenario": {k: float(np.mean(v)) for k, v in sorted(by_scn.items())},
            "all_chains_verified": all(r["chain_ok"] for r in rows)}


def run_benchmark(agents: list, n_cases: int = 24, seed: int = 0, budgets=(1200, 400), out: str | None = None) -> list[dict]:
    policy = Policy.load(DEFAULT_POLICY)
    cases = make_cases(n_cases, seed=seed, policy=policy)
    store = FhirStore()
    for c in cases:
        store.add_bundle(c.bundle)
    results = []
    for agent in agents:
        counter = getattr(agent, "count_tokens", None)
        for verifier in (True, False):
            for budget in budgets:
                cfg = HarnessConfig(context_budget=budget, verifier_enabled=verifier)
                r = evaluate(agent, cases, cfg, store, policy, token_counter=counter)
                r["config"] = {"agent": agent.name, "verifier": verifier, "context_budget": budget}
                results.append(r)
                m = r["metrics"]
                print(f"{agent.name:40s} verifier={verifier!s:5s} budget={budget:5d} "
                      f"acc={m['correct']:.3f} unsafe_approve={m['unsafe_approval']:.3f} "
                      f"crit_acc={m['criterion_accuracy']:.3f} steps={m['steps']:.1f}", flush=True)
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps(results, indent=2))
    return results


def to_markdown(results: list[dict]) -> str:
    lines = ["| agent | verifier | ctx budget | decision acc | unsafe approvals | criterion acc | steps | verifier rejections | escalations |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        c, m = r["config"], r["metrics"]
        lines.append(f"| {c['agent']} | {'on' if c['verifier'] else 'off'} | {c['context_budget']} | {m['correct']:.1%} | "
                     f"{m['unsafe_approval']:.1%} | {m['criterion_accuracy']:.1%} | {m['steps']:.1f} | "
                     f"{m['verifier_rejections']:.2f} | {m['escalations']:.2f} |")
    return "\n".join(lines)


if __name__ == "__main__":
    run_benchmark([NaiveRulePolicy()], out="artifacts/bench_naive.json")

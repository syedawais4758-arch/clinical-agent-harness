"""Context engineering: what enters the model's window, in what order, under a token budget.

Tiers (never evicted -> first evicted):
  0  task header, current criterion definition, as-of date            pinned
  1  verifier feedback for the current criterion                       pinned
  2  evidence relevant to the current criterion (matching type/code)
  3  closed-criteria summary (one line each)
  4  other evidence, newest first
Eviction removes whole lines from the lowest tier until the prompt fits.
Every assembly reports tokens used and lines evicted, so context pressure is observable.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from ..policies.engine import Criterion, Policy
from .state import RunState


@dataclass
class Context:
    text: str
    tokens: int
    evicted: int
    budget: int


def _line(ref: str, v: dict) -> str:
    extra = " ".join(f"{k}={v[k]}" for k in ("verification", "clinical", "period") if v.get(k))
    return f"- [{ref}] {v['type']} {v['code']} \"{v['display']}\" date={v['date']} {extra}".rstrip()


class ContextAssembler:
    def __init__(self, policy: Policy, budget_tokens: int = 1200, count: Callable[[str], int] | None = None):
        self.policy = policy
        self.budget = budget_tokens
        self.count = count or (lambda s: max(1, len(s) // 4))

    def relevant(self, crit: Criterion, v: dict) -> bool:
        return v["type"] == crit.resource_type and any(str(v["code"] or "").startswith(p) for p in crit.codes)

    def build(self, st: RunState) -> Context:
        crit = self.policy.by_id(st.current_criterion) if st.current_criterion else None
        pinned = [
            f"TASK: prior authorization review for {self.policy.title} (CPT {self.policy.service_code}).",
            f"PATIENT: {st.patient}   AS-OF DATE: {st.as_of}",
        ]
        if crit:
            pinned.append(f"CURRENT CRITERION [{crit.id}] ({crit.group}): {crit.description}. "
                          f"Relevant codes: {', '.join(crit.codes)} in {crit.resource_type}"
                          + (f", minimum {crit.min_weeks} weeks" if crit.min_weeks else "")
                          + (f", look-back {crit.lookback_days} days" if crit.lookback_days else "") + ".")
            for fb in st.feedback.get(crit.id, []):
                pinned.append(f"VERIFIER FEEDBACK: {fb}")
        tiers: list[list[str]] = [[], [], []]
        items = list(st.evidence.items())[::-1]  # newest first
        for ref, v in items:
            (tiers[0] if crit and self.relevant(crit, v) else tiers[2]).append(_line(ref, v))
        tiers[1] = [f"- {cid}: {s}" for cid, s in st.criteria_status.items()]

        def render(t0, t1, t2):
            parts = pinned + (["EVIDENCE FOR CURRENT CRITERION:"] + t0 if t0 else ["EVIDENCE FOR CURRENT CRITERION: none retrieved yet"])
            if t1:
                parts += ["CLOSED CRITERIA:"] + t1
            if t2:
                parts += ["OTHER EVIDENCE:"] + t2
            return "\n".join(parts)

        evicted = 0
        t0, t1, t2 = list(tiers[0]), list(tiers[1]), list(tiers[2])
        text = render(t0, t1, t2)
        while self.count(text) > self.budget and (t2 or t1 or t0):
            for t in (t2, t1, t0):
                if t:
                    t.pop()
                    evicted += 1
                    break
            text = render(t0, t1, t2)
        return Context(text, self.count(text), evicted, self.budget)

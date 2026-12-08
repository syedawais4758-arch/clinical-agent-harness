"""Independent verifier: re-derives every criterion claim from source, trusting nothing the agent says.

- "met":          re-fetch each cited resource by reference from the FHIR store (not from the
                  agent's context) and require the typed predicate to hold on exactly those resources.
- "not_met":      a negative cannot be proven by citation; the verifier runs its own exhaustive
                  search under its own scope and requires the predicate to fail on the full chart
                  and no provisional/pending evidence to exist.
- "insufficient": requires evidence that exists but cannot establish the criterion (e.g. a
                  provisional diagnosis); otherwise the agent is told to decide.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from ..fhir.store import FhirStore
from ..policies.engine import Criterion


@dataclass
class Verdict:
    accepted: bool
    reason: str


class Verifier:
    def __init__(self, store: FhirStore):
        self.store = store

    def _relevant(self, crit: Criterion, patient: str) -> list[dict]:
        return [r for p in crit.codes for r in self.store.search(crit.resource_type, patient, p)]

    def check(self, crit: Criterion, status: str, cited: list[str], patient: str, as_of: str) -> Verdict:
        day = date.fromisoformat(as_of)
        if status == "met":
            if crit.kind == "no_recent_procedure":
                ok = crit.check(self._relevant(crit, patient), day)
                return Verdict(ok, "no qualifying procedure in look-back window" if ok
                               else "a qualifying procedure exists inside the look-back window")
            resources = []
            for ref in cited:
                r = self.store.read(ref)
                if r is None:
                    return Verdict(False, f"cited resource {ref} does not exist")
                if (r.get("subject") or {}).get("reference") != patient:
                    return Verdict(False, f"cited resource {ref} belongs to another patient")
                resources.append(r)
            if not resources:
                return Verdict(False, "'met' requires at least one cited resource")
            ok = crit.check(resources, day)
            return Verdict(ok, "cited evidence establishes the criterion" if ok else _why_not(crit, resources, day))
        if status == "not_met":
            rel = self._relevant(crit, patient)
            if crit.check(rel, day):
                return Verdict(False, "the chart contains evidence that establishes this criterion; search again")
            if any(_verification(r) == "provisional" for r in rel):
                return Verdict(False, "a provisional record exists; the criterion is insufficient, not unmet")
            return Verdict(True, "exhaustive search confirms the criterion is not established")
        if status == "insufficient":
            rel = self._relevant(crit, patient)
            if any(_verification(r) == "provisional" for r in rel) and not crit.check(rel, day):
                return Verdict(True, "only provisional evidence exists")
            return Verdict(False, "evidence is decisive; mark the criterion met or not_met")
        return Verdict(False, f"unknown status {status}")


def _verification(r: dict) -> str:
    return ((r.get("verificationStatus") or {}).get("coding") or [{}])[0].get("code", "confirmed")


def _why_not(crit: Criterion, resources: list[dict], day: date) -> str:
    if crit.kind == "condition_present":
        bad = [_verification(r) for r in resources if _verification(r) != "confirmed"]
        if bad:
            return f"cited condition is {bad[0]}, not confirmed"
        return "cited resources do not carry a qualifying code"
    if crit.kind == "therapy_duration":
        return f"cited therapy does not total {crit.min_weeks} weeks within {crit.lookback_days} days of {day}"
    return "criterion not established by cited resources"

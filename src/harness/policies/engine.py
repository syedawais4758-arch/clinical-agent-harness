"""Payer medical-policy criteria as typed, machine-checkable predicates.

A criterion is checked against *specific cited resources*, never "the chart":
the verifier asks "do these resources, and only these, establish the criterion?".
That is what makes an agent's claim auditable.

Example policy: advanced imaging (MRI lumbar spine, CPT 72148) for low back pain,
modelled on the structure common to commercial payer imaging guidelines:
  RED FLAG (any one -> approvable without conservative therapy):
    - suspected cauda equina syndrome (G83.4)
    - history of malignancy (C-codes, Z85.-)
    - progressive neurological deficit / radiculopathy with motor weakness (M54.1-, M51.1-)
  OTHERWISE all required:
    - low back pain diagnosis (M54.5-)
    - >= 6 weeks of physical therapy within the last 6 months (CPT 97110/97140/97161-97163)
    - no lumbar MRI in the past 12 months
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Literal

import yaml

from ..fhir.store import resource_codes, resource_date

Kind = Literal["condition_present", "therapy_duration", "no_recent_procedure"]


@dataclass
class Criterion:
    id: str
    description: str
    kind: Kind
    resource_type: str
    codes: list[str]
    group: Literal["red_flag", "required"]
    min_weeks: int | None = None
    lookback_days: int | None = None

    def check(self, resources: list[dict], as_of: date) -> bool:
        """True iff the cited resources establish this criterion."""
        rel = [r for r in resources if r.get("resourceType") == self.resource_type
               and any(any(c.startswith(p) for p in self.codes) for c in resource_codes(r) if c)]
        if self.lookback_days is not None:
            start = as_of - timedelta(days=self.lookback_days)
            rel = [r for r in rel if (d := resource_date(r)) and start <= d <= as_of]
        if self.kind == "condition_present":
            return any((r.get("clinicalStatus") or {}).get("coding", [{}])[0].get("code", "active") == "active"
                       and (r.get("verificationStatus") or {}).get("coding", [{}])[0].get("code", "confirmed") == "confirmed"
                       for r in rel)
        if self.kind == "therapy_duration":
            days = sum(_duration_days(r) for r in rel)
            return days >= 7 * (self.min_weeks or 0)
        if self.kind == "no_recent_procedure":
            # Cannot be established by citation alone: verified against a full search (see verifier).
            return len(rel) == 0
        raise ValueError(self.kind)


def _duration_days(r: dict) -> int:
    if r["resourceType"] == "Procedure" and r.get("performedPeriod"):
        p = r["performedPeriod"]
        return (date.fromisoformat(p["end"][:10]) - date.fromisoformat(p["start"][:10])).days
    if r["resourceType"] == "MedicationRequest":
        vp = (r.get("dispenseRequest") or {}).get("validityPeriod")
        if vp:
            return (date.fromisoformat(vp["end"][:10]) - date.fromisoformat(vp["start"][:10])).days
    return 0


@dataclass
class Policy:
    id: str
    title: str
    service_code: str
    criteria: list[Criterion] = field(default_factory=list)

    @classmethod
    def load(cls, path: str | Path) -> Policy:
        raw = yaml.safe_load(Path(path).read_text())
        return cls(raw["id"], raw["title"], raw["service_code"], [Criterion(**c) for c in raw["criteria"]])

    def by_id(self, cid: str) -> Criterion:
        return next(c for c in self.criteria if c.id == cid)

    def decide(self, status: dict[str, str]) -> Literal["approve", "deny", "pend"]:
        """status: criterion id -> met | not_met | insufficient."""
        if any(status.get(c.id) == "met" for c in self.criteria if c.group == "red_flag"):
            return "approve"
        req = [status.get(c.id, "insufficient") for c in self.criteria if c.group == "required"]
        if all(s == "met" for s in req):
            return "approve"
        if any(s == "not_met" for s in req):
            return "deny"
        return "pend"


DEFAULT_POLICY = Path(__file__).with_name("lumbar_mri.yaml")

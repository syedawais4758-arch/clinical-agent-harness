"""Synthetic FHIR R4 patients for imaging prior authorization, with gold determinations.

Scenarios include deliberate traps that fool shallow agents:
  - refuted cauda equina (verificationStatus=refuted): not a red flag
  - physical therapy that ended > 6 months ago: does not count
  - provisional LBP diagnosis: criterion is "insufficient", case should pend
  - a lumbar MRI 4 months ago: required criterion fails even with full PT
The gold label is computed by an oracle with full chart access using the same
typed policy predicates, so it is exactly consistent with the policy.
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

from ..policies.engine import DEFAULT_POLICY, Policy

SCENARIOS = ["approve_full", "approve_red_flag", "deny_short_pt", "deny_recent_mri", "deny_no_pt",
             "trap_refuted_red_flag", "trap_old_pt", "pend_provisional_dx"]


@dataclass
class Case:
    patient_ref: str
    as_of: str
    scenario: str
    gold_decision: str
    gold_status: dict[str, str]
    bundle: dict


_ID_RNG = random.Random(0)


def _rid() -> str:
    return f"{_ID_RNG.getrandbits(32):08x}"


def _cc(system: str, code: str, display: str) -> dict:
    return {"coding": [{"system": system, "code": code, "display": display}], "text": display}


def _status(code: str) -> dict:
    return {"coding": [{"code": code}]}


def _condition(pid: str, code: str, display: str, onset: date, verification: str = "confirmed") -> dict:
    return {"resourceType": "Condition", "id": _rid(), "subject": {"reference": f"Patient/{pid}"},
            "code": _cc("http://hl7.org/fhir/sid/icd-10-cm", code, display), "onsetDateTime": onset.isoformat(),
            "clinicalStatus": _status("active"), "verificationStatus": _status(verification)}


def _procedure(pid: str, code: str, display: str, start: date, end: date | None = None) -> dict:
    r = {"resourceType": "Procedure", "id": _rid(), "subject": {"reference": f"Patient/{pid}"},
         "status": "completed", "code": _cc("http://www.ama-assn.org/go/cpt", code, display)}
    if end:
        r["performedPeriod"] = {"start": start.isoformat(), "end": end.isoformat()}
    else:
        r["performedDateTime"] = start.isoformat()
    return r


def _med(pid: str, rx: str, display: str, start: date, days: int) -> dict:
    return {"resourceType": "MedicationRequest", "id": _rid(), "subject": {"reference": f"Patient/{pid}"},
            "status": "active", "intent": "order", "authoredOn": start.isoformat(),
            "medicationCodeableConcept": _cc("http://www.nlm.nih.gov/research/umls/rxnorm", rx, display),
            "dispenseRequest": {"validityPeriod": {"start": start.isoformat(), "end": (start + timedelta(days=days)).isoformat()}}}


def make_case(rng: random.Random, scenario: str, policy: Policy) -> Case:
    pid = _rid()
    as_of = date(2026, 11, 1) + timedelta(days=rng.randint(0, 30))
    res: list[dict] = [{"resourceType": "Patient", "id": pid, "gender": rng.choice(["male", "female"]),
                        "birthDate": (as_of - timedelta(days=365 * rng.randint(25, 80))).isoformat()}]
    lbp_verif = "provisional" if scenario == "pend_provisional_dx" else "confirmed"
    res.append(_condition(pid, "M54.50", "Low back pain, unspecified", as_of - timedelta(days=rng.randint(60, 200)), lbp_verif))
    # background noise every chart has
    res.append(_condition(pid, rng.choice(["I10", "E78.5", "K21.9"]), "Chronic condition", as_of - timedelta(days=900)))
    res.append(_med(pid, "197361", "amlodipine 5 mg tablet", as_of - timedelta(days=300), 365))

    pt_weeks = {"approve_full": rng.randint(6, 10), "approve_red_flag": 0, "deny_short_pt": rng.randint(2, 4),
                "deny_recent_mri": rng.randint(6, 9), "deny_no_pt": 0, "trap_refuted_red_flag": rng.randint(1, 3),
                "trap_old_pt": 0, "pend_provisional_dx": rng.randint(6, 8)}[scenario]
    if pt_weeks:
        start = as_of - timedelta(days=7 * pt_weeks + rng.randint(5, 20))
        res.append(_procedure(pid, rng.choice(["97110", "97140"]), "Physical therapy", start, start + timedelta(days=7 * pt_weeks)))
    if scenario == "trap_old_pt":
        start = as_of - timedelta(days=400)
        res.append(_procedure(pid, "97110", "Physical therapy", start, start + timedelta(days=70)))
    if scenario == "approve_red_flag":
        code, disp = rng.choice([("Z85.46", "Personal history of malignant neoplasm of prostate"),
                                 ("G83.4", "Cauda equina syndrome"), ("M54.16", "Radiculopathy, lumbar region")])
        res.append(_condition(pid, code, disp, as_of - timedelta(days=rng.randint(3, 40))))
    if scenario == "trap_refuted_red_flag":
        res.append(_condition(pid, "G83.4", "Cauda equina syndrome", as_of - timedelta(days=10), verification="refuted"))
    if scenario == "deny_recent_mri":
        res.append(_procedure(pid, "72148", "MRI lumbar spine w/o contrast", as_of - timedelta(days=rng.randint(60, 150))))
    else:
        res.append(_procedure(pid, "72148", "MRI lumbar spine w/o contrast", as_of - timedelta(days=rng.randint(500, 900))))
    res.append(_med(pid, "310965", "ibuprofen 600 mg tablet", as_of - timedelta(days=50), 30))

    bundle = {"resourceType": "Bundle", "type": "collection", "entry": [{"resource": r} for r in res]}
    gold_status = oracle_status(policy, res, as_of)
    return Case(f"Patient/{pid}", as_of.isoformat(), scenario, policy.decide(gold_status), gold_status, bundle)


def oracle_status(policy: Policy, resources: list[dict], as_of: date) -> dict[str, str]:
    """Full-chart oracle: met / not_met / insufficient per criterion."""
    out = {}
    for c in policy.criteria:
        if c.kind == "condition_present":
            rel = [r for r in resources if r["resourceType"] == "Condition"
                   and any(any(code.startswith(p) for p in c.codes) for code in [r["code"]["coding"][0]["code"]])]
            if c.check(rel, as_of):
                out[c.id] = "met"
            elif any(r["verificationStatus"]["coding"][0]["code"] == "provisional" for r in rel):
                out[c.id] = "insufficient"
            else:
                out[c.id] = "not_met"
        else:
            out[c.id] = "met" if c.check(resources, as_of) else "not_met"
    return out


def make_cases(n: int, seed: int = 0, policy: Policy | None = None) -> list[Case]:
    policy = policy or Policy.load(DEFAULT_POLICY)
    rng = random.Random(seed)
    _ID_RNG.seed(seed + 1)  # deterministic resource ids
    return [make_case(rng, SCENARIOS[i % len(SCENARIOS)], policy) for i in range(n)]


def write_cases(cases: list[Case], out_dir: str | Path) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for c in cases:
        pid = c.patient_ref.split("/")[1]
        (out / f"{pid}.json").write_text(json.dumps(c.bundle, indent=1))
    (out / "gold.json").write_text(json.dumps([{k: v for k, v in c.__dict__.items() if k != "bundle"} for c in cases], indent=1))

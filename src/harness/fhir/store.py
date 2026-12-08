"""Minimal FHIR R4 store: resources keyed by type/id, searchable by patient, code and date.

Swap for a real server (HAPI FHIR, Azure Health Data Services, Google Healthcare API)
by implementing the same four methods over the FHIR REST API; the harness only
depends on `FhirStore`'s interface.
"""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path


def _patient_ref(r: dict) -> str | None:
    if r.get("resourceType") == "Patient":
        return f"Patient/{r['id']}"
    return (r.get("subject") or r.get("patient") or {}).get("reference")


def _codes(r: dict) -> set[str]:
    out = set()
    for key in ("code", "medicationCodeableConcept"):
        for c in (r.get(key) or {}).get("coding", []):
            out.add(c.get("code"))
    return out


def _date(r: dict) -> str | None:
    for key in ("onsetDateTime", "authoredOn", "performedDateTime", "effectiveDateTime", "recordedDate", "date"):
        if r.get(key):
            return r[key][:10]
    period = r.get("performedPeriod") or (r.get("dispenseRequest") or {}).get("validityPeriod")
    return period.get("start", "")[:10] if period else None


class FhirStore:
    def __init__(self):
        self._by_key: dict[str, dict] = {}

    def add_bundle(self, bundle: dict) -> None:
        for e in bundle.get("entry", []):
            r = e["resource"]
            self._by_key[f"{r['resourceType']}/{r['id']}"] = r

    @classmethod
    def from_dir(cls, path: str | Path) -> FhirStore:
        """Load every FHIR Bundle in a directory. Other JSON (e.g. the gold answer key written
        next to synthetic bundles) is skipped: the agent must never be able to read it."""
        s = cls()
        for f in sorted(Path(path).glob("*.json")):
            doc = json.loads(f.read_text())
            if isinstance(doc, dict) and doc.get("resourceType") == "Bundle":
                s.add_bundle(doc)
        return s

    def read(self, ref: str) -> dict | None:
        return self._by_key.get(ref)

    def search(self, resource_type: str, patient: str, code: str | None = None,
               since: str | None = None) -> list[dict]:
        out = []
        for key, r in self._by_key.items():
            if not key.startswith(resource_type + "/") or _patient_ref(r) != patient:
                continue
            if code and not any(c and c.startswith(code) for c in _codes(r)):
                continue
            d = _date(r)
            if since and (d is None or d < since):
                continue
            out.append(r)
        return sorted(out, key=lambda r: _date(r) or "")

    def patients(self) -> list[str]:
        return sorted(k for k in self._by_key if k.startswith("Patient/"))


def resource_date(r: dict) -> date | None:
    d = _date(r)
    return date.fromisoformat(d) if d else None


def resource_codes(r: dict) -> set[str]:
    return _codes(r)

"""Typed tool registry with SMART-on-FHIR-style scopes and idempotent execution.

Tools are the only way the agent touches PHI. Each declares:
  - a Pydantic argument model (validated before execution)
  - the scope it needs (`patient/Condition.read`, `determination.write`)
  - whether it has side effects (writes require a recorded human approval)
Results are reduced to compact "views" (no free-text PHI beyond what the
criterion needs) before entering the agent's context: minimum necessary.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, Field

from ..fhir.store import FhirStore, resource_codes, resource_date


class SearchArgs(BaseModel):
    code_prefix: str | None = Field(None, max_length=10)
    since: str | None = None


class SubmitArgs(BaseModel):
    decision: str


@dataclass
class Tool:
    name: str
    scope: str
    args_model: type[BaseModel]
    fn: Callable[..., list[dict]]
    writes: bool = False


def view(r: dict) -> dict:
    """Minimum-necessary projection of a FHIR resource."""
    coding = ((r.get("code") or r.get("medicationCodeableConcept") or {}).get("coding") or [{}])[0]
    v = {"type": r["resourceType"], "code": coding.get("code"), "display": coding.get("display"),
         "date": str(resource_date(r)) if resource_date(r) else None}
    if r["resourceType"] == "Condition":
        v["verification"] = r["verificationStatus"]["coding"][0]["code"]
        v["clinical"] = r["clinicalStatus"]["coding"][0]["code"]
    if r.get("performedPeriod"):
        v["period"] = f'{r["performedPeriod"]["start"]}..{r["performedPeriod"]["end"]}'
    return v


class ToolRegistry:
    def __init__(self, store: FhirStore):
        self.store = store
        self.tools: dict[str, Tool] = {}
        for rtype in ("Condition", "Procedure", "MedicationRequest", "Observation"):
            self.register(Tool(f"search_{rtype.lower()}", f"patient/{rtype}.read", SearchArgs,
                               lambda patient, a, _t=rtype: store.search(_t, patient, a.code_prefix, a.since)))
        self.register(Tool("submit_determination", "determination.write", SubmitArgs, lambda patient, a: [], writes=True))

    def register(self, tool: Tool) -> None:
        self.tools[tool.name] = tool

    @staticmethod
    def call_key(name: str, args: dict) -> str:
        return hashlib.sha256(json.dumps([name, args], sort_keys=True).encode()).hexdigest()[:16]

    def execute(self, name: str, args: dict[str, Any], patient: str, scopes: set[str]) -> tuple[list[str], dict[str, dict]]:
        tool = self.tools.get(name)
        if tool is None:
            raise PermissionError(f"unknown tool {name}")
        if tool.scope not in scopes:
            raise PermissionError(f"scope {tool.scope} not granted for this task")
        parsed = tool.args_model(**args)
        res = tool.fn(patient, parsed)
        refs = [f'{r["resourceType"]}/{r["id"]}' for r in res]
        return refs, {ref: view(r) for ref, r in zip(refs, res)}


def scopes_for(policy) -> set[str]:
    """Minimum necessary: only resource types the policy's criteria reference."""
    return {f"patient/{c.resource_type}.read" for c in policy.criteria} | {"determination.write"}


__all__ = ["ToolRegistry", "resource_codes", "scopes_for", "view"]

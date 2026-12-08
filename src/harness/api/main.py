from __future__ import annotations

import os
from dataclasses import asdict
from pathlib import Path

from fastapi import BackgroundTasks, FastAPI, HTTPException
from pydantic import BaseModel, Field

from ..agents.policies import NaiveRulePolicy
from ..agents.runtime import Harness, HarnessConfig
from ..core.events import EventStore
from ..fhir.store import FhirStore
from ..fhir.synth import make_cases, write_cases
from ..policies.engine import DEFAULT_POLICY, Policy

DATA_DIR = Path(os.getenv("HARNESS_FHIR_DIR", "artifacts/fhir"))
DB_PATH = os.getenv("HARNESS_DB", "artifacts/events.db")
AGENT = os.getenv("HARNESS_AGENT", "naive")          # naive | hf | claude
HF_MODEL = os.getenv("HARNESS_HF_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")

app = FastAPI(title="Clinical Agent Harness", version="1.0.0",
              description="Durable, verifiable prior-authorization agent over FHIR with human approval gates.")
_state: dict = {}


def _agent():
    if AGENT == "hf":
        from ..agents.policies import HFScoringPolicy

        return HFScoringPolicy(HF_MODEL)
    if AGENT == "claude":
        from ..agents.policies import ClaudePolicy

        return ClaudePolicy()
    return NaiveRulePolicy()


def harness() -> Harness:
    if "h" not in _state:
        if not DATA_DIR.exists() or not any(DATA_DIR.glob("*.json")):
            write_cases(make_cases(16, seed=0), DATA_DIR)   # demo data on first start
        Path(DB_PATH).parent.mkdir(parents=True, exist_ok=True)
        agent = _agent()
        _state["h"] = Harness(FhirStore.from_dir(DATA_DIR), Policy.load(DEFAULT_POLICY), agent, EventStore(DB_PATH),
                              HarnessConfig(), getattr(agent, "count_tokens", None))
    return _state["h"]


def set_harness(h: Harness) -> None:
    _state["h"] = h


class StartRun(BaseModel):
    patient: str = Field(..., pattern=r"^Patient/[A-Za-z0-9\-]+$")
    as_of: str = Field(..., pattern=r"^\d{4}-\d{2}-\d{2}$")


class Review(BaseModel):
    reviewer: str = Field(..., min_length=2)
    reason: str | None = None


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/v1/manifest")
def manifest():
    return harness().manifest()


@app.get("/v1/patients")
def patients():
    return harness().store.patients()


@app.post("/v1/runs", status_code=202)
def start_run(req: StartRun, bg: BackgroundTasks):
    h = harness()
    if h.store.read(req.patient) is None:
        raise HTTPException(404, "unknown patient")
    run_id = h.start(req.patient, req.as_of)
    bg.add_task(h.run, run_id)
    return {"run_id": run_id}


@app.get("/v1/runs")
def list_runs():
    return harness().events.runs()


@app.get("/v1/runs/{run_id}")
def get_run(run_id: str):
    st = harness().state(run_id)
    if not st.run_id:
        raise HTTPException(404, "unknown run")
    return asdict(st)


@app.get("/v1/runs/{run_id}/events")
def get_events(run_id: str):
    return [asdict(e) for e in harness().events.events(run_id)]


@app.get("/v1/runs/{run_id}/audit")
def audit(run_id: str):
    ok, bad = harness().events.verify_chain(run_id)
    return {"chain_intact": ok, "first_bad_seq": bad}


@app.post("/v1/runs/{run_id}/resume", status_code=202)
def resume(run_id: str, bg: BackgroundTasks):
    st = harness().state(run_id)
    if st.status != "running":
        raise HTTPException(409, f"run is {st.status}")
    bg.add_task(harness().run, run_id)
    return {"run_id": run_id}


@app.post("/v1/runs/{run_id}/approve")
def approve(run_id: str, review: Review):
    try:
        return asdict(harness().approve(run_id, review.reviewer))
    except RuntimeError as e:
        raise HTTPException(409, str(e)) from e


@app.post("/v1/runs/{run_id}/reject")
def reject(run_id: str, review: Review):
    return asdict(harness().reject(run_id, review.reviewer, review.reason or ""))

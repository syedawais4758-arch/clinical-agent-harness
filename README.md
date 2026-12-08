# clinical-agent-harness

**A crash-safe, auditable runtime for clinical LLM agents, demonstrated on prior authorization.**
The model is one component. The *harness* around it does the rest: event log, scopes, context budget, verifier, approval gate and replay. It decides whether an agent is safe to put in front of a utilization-management nurse.

The task: given a FHIR R4 chart and a payer policy (lumbar-spine MRI, CPT 72148), decide **approve / deny / pend** and justify every criterion with cited FHIR resources. The case mix includes *traps*:
- a red-flag diagnosis that was later **refuted**;
- physical therapy that ended **outside** the look-back window;
- a **provisional** diagnosis that must pend rather than approve.

```
            ┌──────────── LangGraph StateGraph (state = run_id only) ─────────────┐
 request ─► │ start ─► step* ──────────────────────────► decide ─► [human gate] ─► submit
            │           │  candidate actions (search / conclude criterion)       │
            │           ▼                                                         │
            │   Policy.choose(context, candidates)  ◄── ContextAssembler (tiers, │
            │   naive rules │ Qwen2.5 log-lik │ Claude      token budget, evict)  │
            │           │                                                         │
            │           ▼                                                         │
            │   ToolRegistry (SMART-style scopes) ──► FHIR store                  │
            │           │                                                         │
            │   Verifier: re-derives each claim from source, never trusts agent   │
            └──────────────────────┬──────────────────────────────────────────────┘
                                   ▼
             EventStore (SQLite, SHA-256 hash chain, idempotency keys) ─► fold() = state
```

## Why each piece exists

| Harness component | Failure it prevents | Where |
|---|---|---|
| Event-sourced, hash-chained log | Lost or forged audit trail; duplicate tool calls after a crash | [core/events.py](src/harness/core/events.py), [core/state.py](src/harness/core/state.py) |
| Graph state = run id; every node re-folds the log | A crash mid-run resumes exactly where it stopped | [agents/runtime.py](src/harness/agents/runtime.py) |
| Candidate-constrained action decoding | Malformed or hallucinated tool calls (the model ranks *valid* actions by log-likelihood) | [agents/policies.py](src/harness/agents/policies.py) |
| SMART-on-FHIR-style scopes | The agent reading resource types the task does not need (minimum necessary) | [core/tools.py](src/harness/core/tools.py) |
| Tiered context assembler with eviction | Silent truncation of the criterion or of verifier feedback under a small window | [core/context.py](src/harness/core/context.py) |
| Independent verifier | Unsafe approvals from refuted, provisional or out-of-window evidence | [core/verifier.py](src/harness/core/verifier.py) |
| Escalation forces *pend*; human approve/reject | Autonomous adverse determinations | [agents/runtime.py](src/harness/agents/runtime.py) |
| Harness manifest endpoint | Undisclosed automation in a regulated decision | `GET /v1/manifest` |

## Results (synthetic FHIR, 24 cases × 8 scenarios, `harness bench`)

| agent | verifier | ctx budget (tokens) | decision acc | **unsafe approvals** | criterion acc | steps |
|---|---|---|---|---|---|---|
| naive-rules | on | 1200 | **100.0%** | **0.0%** | 100.0% | 20.9 |
| naive-rules | on | 400 | 100.0% | 0.0% | 100.0% | 20.9 |
| naive-rules | off | 1200 | 37.5% | 62.5% | 87.5% | 20.0 |
| naive-rules | off | 400 | 37.5% | 62.5% | 87.5% | 20.0 |

The rule policy alone gets 87.5% of *criteria* right, yet only 37.5% of *decisions*, because every trap case becomes an approval. The verifier rejects on average 0.88 claims per case and feeds back the reason. That closes the gap without changing the policy. This is the argument for harness engineering: **safety comes from the runtime, not from hoping the model is right.**

### Swapping in a local LLM policy (`Qwen/Qwen2.5-0.5B-Instruct`, log-likelihood action ranking)

Setup: 8 cases, one per scenario including the three traps, with a 1,200-token context budget. The run is CPU-only: about 5 minutes per case with the verifier on.

| agent | verifier | decision acc | **unsafe approvals** | criterion acc | steps | verifier rejections | escalations to human |
|---|---|---|---|---|---|---|---|
| naive-rules | on | 100.0% | **0.0%** | 100.0% | 20.9 | 0.9 | 0.0 |
| naive-rules | off | 37.5% | 62.5% | 87.5% | 20.0 | 0 | 0 |
| Qwen2.5-0.5B | on | 25.0% | **0.0%** | 18.8% | 21.8 | **14.6** | **4.9** |
| Qwen2.5-0.5B | off | 25.0% | 12.5% | 18.8% | 12.0 | 0 | 0 |

A 0.5B model is a poor prior-auth reasoner: 19% of criteria are right. The harness still keeps it **safe**:
- With the verifier on, 14.6 of its claims per case are rejected. After repeated rejections the run escalates, and escalation forces *pend*, a human decision, rather than a guess. Unsafe approvals: 0%.
- With the verifier off, the same model approves a case it should not have (12.5%), and nothing stops it.
- Every run's event hash chain verified in all four configurations.

The ranking this table supports: a weak model inside a strong harness fails *safe* (it pends), while a weak or rule-based policy without the harness fails *unsafe* (it approves). Swapping in a stronger policy, such as `--agents claude`, should raise decision accuracy. It should not change the unsafe-approval column, because that is the harness's job.

## Quickstart

The project is managed with [uv](https://docs.astral.sh/uv/) and [just](https://just.systems). `uv.lock` pins all 88 packages, with the CPU-only PyTorch index set in `pyproject.toml`, so a laptop, CI and the container resolve identical versions.

```bash
just sync                       # uv sync: .venv from uv.lock
just test                       # 22 fast tests
just synth                      # synthetic FHIR bundles + gold answer key -> artifacts/fhir
just bench                      # agents x verifier x context-budget ablation
just run Patient/<id> 2026-11-03          # one prior-auth run, event log printed
just audit                      # recompute every run's hash chain; exit 1 on tampering
just serve                      # FastAPI on :8000
```

### Proof the audit trail is tamper-evident

A real session on the `trap_refuted_red_flag` case. The chart contains a cauda-equina diagnosis whose verification status is `refuted`:

```text
$ harness run Patient/f1fd42a2 2026-11-03
  ... "decision": "deny", "verifier_rejections": 2, "tool_calls": 14, "steps": 22
$ harness audit
2baa1812894e  Patient/f1fd42a2         ok
$ sqlite3 artifacts/events.db "UPDATE events SET payload='{\"decision\": \"approve\"}' WHERE seq=53"
$ harness audit
2baa1812894e  Patient/f1fd42a2         TAMPERED at seq 53          # exit code 1
```

Two of the agent's claims were rejected by the verifier on the way. One was the refuted red flag, which would otherwise have produced an approval. Rewriting the final decision in the database is detected at exactly the edited event.

### API

| Method | Path | Purpose |
|---|---|---|
| GET | `/v1/manifest` | Harness disclosure: model, tools, scopes, verifier, budgets |
| GET | `/v1/patients` | Synthetic patients available |
| POST | `/v1/runs` | Start a run (202) |
| GET | `/v1/runs/{id}` · `/events` · `/audit` | State, raw events, hash-chain verification |
| POST | `/v1/runs/{id}/resume` | Resume after a crash (idempotent) |
| POST | `/v1/runs/{id}/approve` · `/reject` | Human gate |

## Engineering

- `just test` (fast) or `just test-models` (includes the Hugging Face policy).
- **CI** (`astral-sh/setup-uv`, `uv sync --locked`) runs tests and lint, then a **benchmark gate**. The build fails if any configuration with the verifier on produces an unsafe approval, or if any run's hash chain does not verify.
- **Docker:** built from `uv.lock` in a cached dependency layer (`ghcr.io/astral-sh/uv` base).
- **Packaging:** hatchling build backend, with PEP 735 dependency groups for dev tooling.
- ADRs: [docs/adr/](docs/adr/)
  1. event-sourced runs
  2. constrained action decoding
  3. independent verifier
  4. minimum-necessary context
  5. disclose the harness

Stack: Python 3.12, FastAPI, LangGraph, PyTorch, Hugging Face Transformers, Anthropic SDK (optional), SQLite.

*All patient data is synthetic. Not for clinical use.*

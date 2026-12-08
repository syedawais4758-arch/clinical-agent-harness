# ADR-0001: Event-sourced, hash-chained runs

**Context.** Long-horizon agents crash, time out and get redeployed mid-run. Clinical review also
needs a complete audit trail of every PHI access and every claim the agent made.

**Decision.** The append-only event log (SQLite/WAL; Postgres in production) is the single source of
truth. `RunState` is a pure fold over events; no mutable state exists outside the log. Each event's
SHA-256 covers its predecessor's hash, so any edit or deletion breaks the chain (`/v1/runs/{id}/audit`).
Tool calls carry idempotency keys; on resume, completed calls are skipped.

**Consequences.** Resume-after-crash is tested (`test_crash_and_resume_without_repeating_tool_calls`).
Replay gives exact reproduction for incident review. Cost: state is recomputed per step (O(events));
fine at agent scale (tens to hundreds of events per run), snapshotting can be added if needed.

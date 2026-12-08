"""harness - generate data, run the agent, benchmark harness configurations."""
from __future__ import annotations

import json
from pathlib import Path

import typer

app = typer.Typer(add_completion=False, help=__doc__)


def _agents(names: list[str], hf_model: str):
    from .agents.policies import ClaudePolicy, HFScoringPolicy, NaiveRulePolicy

    out = []
    for n in names:
        if n == "naive":
            out.append(NaiveRulePolicy())
        elif n == "claude":
            out.append(ClaudePolicy())
        else:
            out.append(HFScoringPolicy(n if "/" in n else hf_model))
    return out


@app.command()
def synth(n: int = 16, seed: int = 0, out: Path = Path("artifacts/fhir")):
    """Write synthetic FHIR bundles + gold determinations."""
    from .fhir.synth import make_cases, write_cases

    write_cases(make_cases(n, seed), out)
    typer.echo(f"wrote {n} patients to {out}")


@app.command()
def bench(agents: str = "naive,Qwen/Qwen2.5-0.5B-Instruct", n_cases: int = 24, budgets: str = "1200,400",
          out: str = "artifacts/bench.json", hf_model: str = "Qwen/Qwen2.5-0.5B-Instruct"):
    """Agent x verifier x context-budget ablation on identical cases."""
    from .bench.run import run_benchmark, to_markdown

    res = run_benchmark(_agents(agents.split(","), hf_model), n_cases=n_cases,
                        budgets=tuple(int(b) for b in budgets.split(",")), out=out)
    md = to_markdown(res)
    Path(out).with_suffix(".md").write_text(md + "\n")
    typer.echo(md)


@app.command()
def run(patient: str, as_of: str, agent: str = "naive", db: str = "artifacts/events.db",
        fhir_dir: Path = Path("artifacts/fhir"), approve_as: str = typer.Option(None)):
    from dataclasses import asdict

    from .agents.runtime import Harness
    from .core.events import EventStore
    from .fhir.store import FhirStore
    from .policies.engine import DEFAULT_POLICY, Policy

    ag = _agents([agent], "Qwen/Qwen2.5-0.5B-Instruct")[0]
    h = Harness(FhirStore.from_dir(fhir_dir), Policy.load(DEFAULT_POLICY), ag, EventStore(db),
                token_counter=getattr(ag, "count_tokens", None))
    rid = h.start(patient, as_of)
    st = h.run(rid)
    if approve_as and st.status == "awaiting_approval":
        st = h.approve(rid, approve_as)
    typer.echo(json.dumps(asdict(st), indent=2))


@app.command()
def audit(db: str = "artifacts/events.db"):
    """Recompute the hash chain of every run in an event store; exit 1 if any run was tampered with."""
    from .core.events import EventStore

    store = EventStore(db)
    bad = 0
    for r in store.runs():
        ok, seq = store.verify_chain(r["run_id"])
        bad += not ok
        typer.echo(f"{r['run_id']}  {r['patient']:<24} {'ok' if ok else f'TAMPERED at seq {seq}'}")
    raise typer.Exit(1 if bad else 0)


@app.command()
def serve(host: str = "0.0.0.0", port: int = 8000):
    import uvicorn

    uvicorn.run("harness.api.main:app", host=host, port=port)


if __name__ == "__main__":
    app()

# clinical-agent-harness - `just` lists recipes. Everything runs through uv: `uv sync` creates
# .venv from uv.lock, so a laptop, CI and the container resolve identical versions.

default:
    @just --list

# create/refresh .venv from the lockfile (dev group + Claude extra)
sync:
    uv sync --extra claude

# fast suite: event log, fold/resume, scopes, context budget, verifier, runtime, API
test *args:
    uv run pytest -q -m "not model" {{args}}

# include the Hugging Face policy tests
test-models:
    RUN_MODEL_TESTS=1 uv run pytest -q

lint:
    uv run ruff check src tests

# synthetic FHIR R4 bundles -> artifacts/fhir
synth n="16":
    uv run harness synth --n {{n}}

# ablation table: agents x verifier x context budget
bench agents="naive,Qwen/Qwen2.5-0.5B-Instruct" cases="24":
    uv run harness bench --agents {{agents}} --n-cases {{cases}}

# one prior-auth run with the event log printed
run patient as_of agent="naive":
    uv run harness run {{patient}} {{as_of}} --agent {{agent}}

# verify the hash chain of every run in the event store
audit db="artifacts/events.db":
    uv run harness audit --db {{db}}

serve:
    uv run harness serve

up:
    docker compose up --build -d

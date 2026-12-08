"""Exercise the CLI exactly as a user would: synth -> run -> audit (and catch tampering)."""
import json
import sqlite3

from typer.testing import CliRunner

from harness.cli import app
from harness.fhir.store import FhirStore

runner = CliRunner()


def test_answer_key_is_not_loaded_into_the_store(tmp_path):
    assert runner.invoke(app, ["synth", "--n", "8", "--out", str(tmp_path)]).exit_code == 0
    assert (tmp_path / "gold.json").exists()
    store = FhirStore.from_dir(tmp_path)
    assert store.read("gold") is None and not any("gold" in k for k in store._by_key)


def test_synth_run_audit_and_tamper_detection(tmp_path):
    fhir, db = tmp_path / "fhir", tmp_path / "events.db"
    runner.invoke(app, ["synth", "--n", "8", "--out", str(fhir)])
    case = next(c for c in json.loads((fhir / "gold.json").read_text()) if c["scenario"] == "trap_refuted_red_flag")
    r = runner.invoke(app, ["run", case["patient_ref"], case["as_of"], "--db", str(db), "--fhir-dir", str(fhir)])
    assert r.exit_code == 0, r.output
    assert runner.invoke(app, ["audit", "--db", str(db)]).exit_code == 0

    con = sqlite3.connect(db)
    con.execute("""UPDATE events SET payload = '{"decision": "approve"}' WHERE seq = 1""")   # rewrite history
    con.commit()
    con.close()
    out = runner.invoke(app, ["audit", "--db", str(db)])
    assert out.exit_code == 1 and "TAMPERED at seq 1" in out.output

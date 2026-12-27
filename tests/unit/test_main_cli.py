"""Unit tests covering CLI entrypoints and error paths in app/main.py."""

import sys
from unittest.mock import MagicMock

import pytest

import app.main as app_main


def test_setup_knowledge_base_passes_reseed(monkeypatch):
    fake_vm = MagicMock()
    fake_vm.seed_initial_knowledge_base.return_value = 6
    captured = {}

    def fake_vm_ctor(force_reseed=False):
        captured["force_reseed"] = force_reseed
        return fake_vm

    monkeypatch.setattr(app_main, "VectorStoreManager", fake_vm_ctor)
    app_main.setup_knowledge_base(force_reseed=True)
    assert captured["force_reseed"] is True
    fake_vm.seed_initial_knowledge_base.assert_called_once_with(force_reseed=True)


def test_ingest_file_missing_exits(tmp_path):
    with pytest.raises(SystemExit) as exc:
        app_main.ingest_file(str(tmp_path / "does_not_exist.txt"))
    assert exc.value.code == 1


def test_ingest_file_valid_adds_chunks(tmp_path, monkeypatch, capsys):
    sample = tmp_path / "guide.txt"
    sample.write_text("KDIGO guideline update for CKD management.", encoding="utf-8")

    fake_summary = MagicMock(status="success")
    fake_chunks = [MagicMock()]
    fake_ingestor = MagicMock()
    fake_ingestor.process_file.return_value = (fake_summary, fake_chunks)
    fake_vm = MagicMock()

    monkeypatch.setattr(app_main, "DocumentIngestor", lambda: fake_ingestor)
    monkeypatch.setattr(app_main, "VectorStoreManager", lambda: fake_vm)

    app_main.ingest_file(str(sample))
    fake_vm.add_chunks.assert_called_once_with(fake_chunks)
    assert "Successfully ingested 1 chunks" in capsys.readouterr().out


def test_ingest_file_duplicate_skips_add(tmp_path, monkeypatch, capsys):
    sample = tmp_path / "dup.txt"
    sample.write_text("Duplicate text.", encoding="utf-8")

    fake_ingestor = MagicMock()
    fake_ingestor.process_file.return_value = (MagicMock(status="duplicate_skipped"), [])
    fake_vm = MagicMock()

    monkeypatch.setattr(app_main, "DocumentIngestor", lambda: fake_ingestor)
    monkeypatch.setattr(app_main, "VectorStoreManager", lambda: fake_vm)

    app_main.ingest_file(str(sample))
    fake_vm.add_chunks.assert_not_called()
    assert "duplicate_skipped" in capsys.readouterr().out


def test_start_server_invokes_uvicorn(monkeypatch):
    uvicorn_mock = MagicMock()
    monkeypatch.setattr(app_main, "uvicorn", uvicorn_mock)
    app_main.start_server()
    uvicorn_mock.run.assert_called_once()


def test_run_cli_pipeline_verified_and_halted(monkeypatch, capsys):
    fake_graph = MagicMock()
    fake_graph.stream.return_value = iter([{"historian": {"reasoning": "Parsed labs"}}])
    fake_state = MagicMock()
    fake_state.values = {"final_report": "CLINICAL BRIEFING REPORT"}
    fake_graph.get_state.return_value = fake_state
    monkeypatch.setattr(app_main, "create_medical_graph", lambda: fake_graph)

    app_main.run_cli_pipeline(patient_id="PAT-CLI-1", query="Test query")
    out = capsys.readouterr().out
    assert "FINAL GENERATED BRIEFING" in out
    assert "CLINICAL BRIEFING REPORT" in out

    fake_state.values = {"final_report": "", "contradictions": ["Renal stenosis"]}
    app_main.run_cli_pipeline(patient_id="PAT-CLI-2", query="Test halt")
    out2 = capsys.readouterr().out
    assert "PIPELINE TERMINATED" in out2


def test_main_cli_routing(monkeypatch):
    called = []
    monkeypatch.setattr(
        app_main,
        "setup_knowledge_base",
        lambda force_reseed=False: called.append(("setup", force_reseed)),
    )
    monkeypatch.setattr(app_main, "ingest_file", lambda p: called.append(("ingest", p)))
    monkeypatch.setattr(app_main, "start_server", lambda: called.append(("server", True)))
    monkeypatch.setattr(
        app_main,
        "run_cli_pipeline",
        lambda patient_id, query: called.append(("cli", patient_id, query)),
    )

    monkeypatch.setattr(sys, "argv", ["app.main", "--setup-db", "--reseed"])
    app_main.main()
    monkeypatch.setattr(sys, "argv", ["app.main", "--ingest", "file.txt"])
    app_main.main()
    monkeypatch.setattr(sys, "argv", ["app.main", "--server"])
    app_main.main()
    monkeypatch.setattr(sys, "argv", ["app.main", "--patient-id", "PAT-X", "--query", "Q"])
    app_main.main()

    assert called == [
        ("setup", True),
        ("ingest", "file.txt"),
        ("server", True),
        ("cli", "PAT-X", "Q"),
    ]

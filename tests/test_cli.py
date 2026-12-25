import re
from datetime import UTC, datetime
from pathlib import Path

import pytest

from marma.cli import main
from marma.documents import CompiledProcedures, ProcedureCandidate
from marma.embedders import HashingEmbedder
from marma.engine import MarmaEngine
from marma.providers.openai import DEFAULT_EMBEDDING_DIMENSIONS
from marma.settings import MarmaSettings
from marma.stores.sqlite import SQLiteStore
from tests.fakes import FakeLLM, make_pdf

_ENV_VARS = (
    "MARMA_API_KEY",
    "MARMA_PROVIDER",
    "MARMA_BASE_URL",
    "MARMA_DB_PATH",
    "MARMA_LLM_MODEL",
    "MARMA_EMBEDDING_MODEL",
    "MARMA_EMBEDDING_DIMENSIONS",
)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in _ENV_VARS:
        monkeypatch.delenv(name, raising=False)


def test_init_creates_database_and_prints_host_config(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "memory.db"
    monkeypatch.setenv("MARMA_API_KEY", "test-key")

    async def fake_probe(llm: object, embedder: object) -> None:
        return None

    monkeypatch.setattr("marma.cli._probe", fake_probe)

    code = main(["init", "--db", str(db_path), "--tenant", "alice", "--app", "opencode"])

    out = capsys.readouterr().out
    assert code == 0
    assert db_path.exists()
    assert "MARMA_DB_PATH" in out
    assert "marma-mcp" in out
    assert "alice" in out
    assert "probe: ok" in out
    assert "{env:MARMA_API_KEY}" in out
    assert "test-key" not in out


def test_init_requires_api_key_for_openai(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(["init", "--db", str(tmp_path / "memory.db")])
    assert code == 2
    assert "MARMA_API_KEY" in capsys.readouterr().err


def test_init_litellm_requires_embedding_dimensions(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MARMA_PROVIDER", "litellm")
    code = main(["init", "--db", str(tmp_path / "memory.db")])
    assert code == 2
    assert "MARMA_EMBEDDING_DIMENSIONS" in capsys.readouterr().err


def test_init_reports_probe_failure_without_writing_secrets(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MARMA_API_KEY", "test-key")

    async def failing_probe(llm: object, embedder: object) -> str:
        return "bad key"

    monkeypatch.setattr("marma.cli._probe", failing_probe)
    code = main(["init", "--db", str(tmp_path / "memory.db"), "--host", "claude"])
    captured = capsys.readouterr()
    assert code == 1
    assert "probe: failed - bad key" in captured.err
    assert "sk-..." not in captured.out
    assert "Set MARMA_API_KEY in the server's environment" in captured.out


def test_init_preserves_provider_settings_in_host_config(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MARMA_PROVIDER", "litellm")
    monkeypatch.setenv("MARMA_BASE_URL", "http://localhost:11434")
    monkeypatch.setenv("MARMA_LLM_MODEL", "ollama/llama3.1")
    monkeypatch.setenv("MARMA_EMBEDDING_MODEL", "ollama/nomic-embed-text")
    monkeypatch.setenv("MARMA_EMBEDDING_DIMENSIONS", "768")

    async def fake_probe(llm: object, embedder: object) -> None:
        return None

    monkeypatch.setattr("marma.cli._probe", fake_probe)
    code = main(
        [
            "init",
            "--db",
            str(tmp_path / "litellm.db"),
            "--tenant",
            "alice",
            "--host",
            "opencode",
        ]
    )
    out = capsys.readouterr().out
    assert code == 0
    assert '"MARMA_PROVIDER": "litellm"' in out
    assert '"MARMA_BASE_URL": "http://localhost:11434"' in out
    assert '"MARMA_LLM_MODEL": "ollama/llama3.1"' in out
    assert '"MARMA_EMBEDDING_MODEL": "ollama/nomic-embed-text"' in out
    assert '"MARMA_EMBEDDING_DIMENSIONS": "768"' in out
    assert "{env:MARMA_API_KEY}" not in out


def test_demo_falls_back_to_offline_without_configuration(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(["demo", "--db", str(tmp_path / "demo.db")])
    out = capsys.readouterr().out
    assert code == 0
    assert "offline bag-of-words" in out
    assert "using offline embedder" in out


def test_demo_seeds_and_recalls_offline(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    db_path = tmp_path / "demo.db"

    code = main(["demo", "--db", str(db_path), "--offline"])

    out = capsys.readouterr().out
    assert code == 0
    assert db_path.exists()
    assert "Seeded" in out
    assert "migrations" in out


@pytest.mark.parametrize("suffix", [".md", ".PDF"])
def test_docs_add_list_show_remove(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    suffix: str,
) -> None:
    db = tmp_path / "docs.db"
    document_path = tmp_path / f"refund{suffix}"
    quote = "Refunds over $500 require manager approval."
    if suffix == ".PDF":
        document_path.write_bytes(make_pdf(quote))
    else:
        document_path.write_text(f"# Refund Policy\n{quote}\n", encoding="utf-8")
    settings = MarmaSettings()
    dimensions = settings.embedding_dimensions or DEFAULT_EMBEDDING_DIMENSIONS
    compiled = CompiledProcedures(
        procedures=[
            ProcedureCandidate(
                trigger_condition="When a customer requests a refund over $500",
                lesson="require manager approval before approving the refund",
                tags=["approval"],
                salience=0.8,
                rule_key="refund-approval",
                quote=quote,
                section="Refund Policy",
            )
        ]
    )
    now = datetime(2026, 1, 1, tzinfo=UTC)

    def fake_create_engine(*args: object, **kwargs: object) -> MarmaEngine:
        path = kwargs.get("db_path") or args[0] or db
        store = SQLiteStore(
            Path(str(path)),
            embedding_model=settings.embedding_model,
            dimensions=dimensions,
        )
        return MarmaEngine(
            store=store,
            llm=FakeLLM(compiled=compiled),
            embedder=HashingEmbedder(dimensions),
            clock=lambda: now,
        )

    monkeypatch.setattr("marma.cli.create_engine", fake_create_engine)

    code = main(
        [
            "docs",
            "add",
            str(document_path),
            "--db",
            str(db),
            "--key",
            "refund-policy",
            "--kind",
            "policy",
            "--title",
            "Refund Policy",
        ]
    )
    add_out = capsys.readouterr().out
    assert code == 0
    assert "ingested refund-policy (" in add_out
    assert "created=1" in add_out
    assert "processed: 1/1 chunks, 1 procedures, 1 LLM calls" in add_out
    match = re.search(r"\(([0-9a-f]{32})\)", add_out)
    assert match is not None
    document_id = match.group(1)

    code = main(["docs", "list", "--db", str(db)])
    list_out = capsys.readouterr().out
    assert code == 0
    assert "refund-policy" in list_out
    assert "Refund Policy" in list_out
    assert "1 rule" in list_out
    assert document_id in list_out

    code = main(["docs", "show", document_id, "--db", str(db)])
    show_out = capsys.readouterr().out
    assert code == 0
    assert f"Refund Policy [policy] refund-policy ({document_id})" in show_out
    assert "When a customer requests a refund over $500: require manager approval" in show_out
    assert "When When" not in show_out

    code = main(["docs", "remove", document_id, "--db", str(db)])
    remove_out = capsys.readouterr().out
    assert code == 0
    assert "deleted 1 document-only memories" in remove_out
    assert "removed 1 evidence links" in remove_out

    code = main(["docs", "list", "--db", str(db)])
    assert code == 0
    assert "No documents." in capsys.readouterr().out


def test_docs_add_rejects_unsupported_extension(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    unsupported = tmp_path / "document.docx"
    unsupported.write_text("not supported", encoding="utf-8")

    code = main(["docs", "add", str(unsupported), "--db", str(tmp_path / "x.db")])

    assert code == 2
    assert "Unsupported document type" in capsys.readouterr().err


def test_docs_add_rejects_directory_before_ingesting_any_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    document = tmp_path / "policy.md"
    document.write_text("Refunds require approval.", encoding="utf-8")
    db = tmp_path / "marma.db"

    code = main(["docs", "add", str(document), str(tmp_path), "--db", str(db)])

    assert code == 2
    assert "Expected a document file" in capsys.readouterr().err
    assert not db.exists()

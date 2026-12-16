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
from tests.fakes import FakeLLM

_ENV_VARS = (
    "MARMA_LLM_API_KEY",
    "MARMA_EMBEDDING_API_KEY",
    "OPENAI_API_KEY",
    "MARMA_DB_PATH",
    "MARMA_EMBEDDING_DIMENSIONS",
)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in _ENV_VARS:
        monkeypatch.delenv(name, raising=False)


def test_init_creates_database_and_prints_host_config(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    db_path = tmp_path / "memory.db"

    code = main(["init", "--db", str(db_path), "--tenant", "alice", "--app", "opencode"])

    out = capsys.readouterr().out
    assert code == 0
    assert db_path.exists()
    assert "MARMA_DB_PATH" in out
    assert "marma-mcp" in out
    assert "alice" in out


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


def test_docs_add_list_show_remove(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db = tmp_path / "docs.db"
    document_path = tmp_path / "refund.md"
    document_path.write_text(
        "# Refund Policy\nRefunds over $500 require manager approval.\n",
        encoding="utf-8",
    )
    settings = MarmaSettings()
    dimensions = settings.embedding_dimensions or DEFAULT_EMBEDDING_DIMENSIONS
    compiled = CompiledProcedures(
        procedures=[
            ProcedureCandidate(
                trigger_condition="customer requests a refund over $500",
                lesson="require manager approval before approving the refund",
                tags=["approval"],
                salience=0.8,
                rule_key="refund-approval",
                quote="Refunds over $500 require manager approval.",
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
    assert "ingested refund-policy v1" in add_out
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
    assert f"Refund Policy [policy] refund-policy v1 ({document_id})" in show_out
    assert "require manager approval" in show_out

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
    unsupported = tmp_path / "document.pdf"
    unsupported.write_text("not supported", encoding="utf-8")

    code = main(["docs", "add", str(unsupported), "--db", str(tmp_path / "x.db")])

    assert code == 2
    assert "Unsupported document type" in capsys.readouterr().err

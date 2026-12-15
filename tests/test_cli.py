from pathlib import Path

import pytest

from marma.cli import main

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

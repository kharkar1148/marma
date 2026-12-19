from pathlib import Path

import pytest

from marma import (
    ConfigurationError,
    MarmaEngine,
    MarmaSettings,
    Scope,
    create_engine,
    format_recall,
)
from marma.models import WisdomCandidate
from marma.reconciliation import ExtractionCandidate, ExtractionResult
from tests.fakes import FakeEmbedder, FakeLLM

SCOPE = Scope(tenant_id="acme", app_id="support-bot")
TRIGGER = "deploy fails on staging"
QUERY = "staging deploy"
TEXT = "The staging deploy failed again after the migration step ran."


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "MARMA_API_KEY",
        "MARMA_PROVIDER",
        "MARMA_BASE_URL",
        "MARMA_DB_PATH",
        "MARMA_EMBEDDING_DIMENSIONS",
        "OPENAI_API_KEY",
        "MARMA_LLM_API_KEY",
        "MARMA_EMBEDDING_API_KEY",
    ):
        monkeypatch.delenv(name, raising=False)


def fake_providers() -> tuple[FakeLLM, FakeEmbedder]:
    llm = FakeLLM(
        candidates=ExtractionResult(
            candidates=[
                ExtractionCandidate(
                    specific=WisdomCandidate(
                        trigger_condition=TRIGGER,
                        lesson="run migrations before deploying",
                        salience=0.8,
                    ),
                    generic=None,
                )
            ]
        )
    )
    embedder = FakeEmbedder({TRIGGER: [1.0, 0.0, 0.0], QUERY: [1.0, 0.0, 0.0]})
    return llm, embedder


async def test_create_engine_returns_engine_and_creates_database(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MARMA_API_KEY", "test-key")
    db_path = tmp_path / "marma.db"

    engine = create_engine(MarmaSettings(), db_path=db_path)
    try:
        assert isinstance(engine, MarmaEngine)
        assert db_path.exists()
    finally:
        await engine.close()


def test_missing_llm_key_is_reported(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match="MARMA_API_KEY"):
        create_engine(MarmaSettings(), db_path=tmp_path / "marma.db")


async def test_end_to_end_with_persistence(tmp_path: Path) -> None:
    db_path = tmp_path / "marma.db"
    llm, embedder = fake_providers()

    engine = create_engine(MarmaSettings(), db_path=db_path, llm=llm, embedder=embedder)
    result = await engine.remember(SCOPE, TEXT)
    assert len(result.added) == 1
    await engine.close()

    reopened = create_engine(MarmaSettings(), db_path=db_path, llm=llm, embedder=embedder)
    try:
        hits = await reopened.recall(SCOPE, QUERY)
        assert [hit.record.id for hit in hits] == result.added
        block = format_recall(hits)
        assert "run migrations before deploying" in block

        report = await reopened.consolidate(SCOPE)
        assert report.expired == []
        assert await reopened.prune(SCOPE) == 0
    finally:
        await reopened.close()


async def test_reopening_with_different_embedding_model_is_rejected(tmp_path: Path) -> None:
    db_path = tmp_path / "marma.db"
    llm, embedder = fake_providers()
    first = create_engine(MarmaSettings(), db_path=db_path, llm=llm, embedder=embedder)
    await first.close()

    other_settings = MarmaSettings(embedding_model="text-embedding-3-large")
    with pytest.raises(ConfigurationError, match="embedding_model"):
        create_engine(other_settings, db_path=db_path, llm=llm, embedder=embedder)

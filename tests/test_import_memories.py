from pathlib import Path

from marma import MarmaSettings, Scope, create_engine
from tests.fakes import FakeEmbedder, FakeLLM

SCOPE = Scope(tenant_id="acme")
TRIGGER = "deploy fails"
QUERY = "deploy"


async def test_import_memories_skips_llm(tmp_path: Path) -> None:
    llm = FakeLLM()
    embedder = FakeEmbedder({TRIGGER: [1.0, 0.0, 0.0], QUERY: [1.0, 0.0, 0.0]})
    engine = create_engine(
        MarmaSettings(), db_path=tmp_path / "marma.db", llm=llm, embedder=embedder
    )
    try:
        ids = await engine.import_memories(
            SCOPE,
            [(TRIGGER, "run migrations first"), ("  ", "ignored")],
        )
        assert len(ids) == 1
        hits = await engine.recall(SCOPE, QUERY)
        assert [hit.record.id for hit in hits] == ids
        assert llm.calls == []
    finally:
        await engine.close()

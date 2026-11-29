from collections.abc import AsyncIterator
from pathlib import Path

import pytest

from marma.protocols import MemoryStore
from marma.stores.memory import InMemoryStore
from marma.stores.sqlite import SQLiteStore

TEST_DIMENSIONS = 2


@pytest.fixture(params=["memory", "sqlite"])
async def store(request: pytest.FixtureRequest, tmp_path: Path) -> AsyncIterator[MemoryStore]:
    if request.param == "memory":
        yield InMemoryStore()
        return
    sqlite_store = SQLiteStore(
        tmp_path / "marma.db",
        embedding_model="test-model",
        dimensions=TEST_DIMENSIONS,
    )
    yield sqlite_store
    await sqlite_store.close()

from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path

import pytest

from marma.documents import CompiledProcedures
from marma.engine import MarmaEngine
from marma.models import Horizon, Scope, WisdomRecord
from marma.stores.memory import InMemoryStore
from tests.fakes import FakeEmbedder, FakeLLM, make_pdf


def test_memories_api_filters_and_deletes_only_in_selected_scope(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MARMA_UI_DB", str(tmp_path / "ui.db"))
    monkeypatch.setenv("MARMA_API_KEY", "test-key")

    from examples.ui import server

    now = datetime.now(UTC)
    selected = Scope(tenant_id="tenant", app_id="selected", namespace="support")
    other = Scope(tenant_id="tenant", app_id="other", namespace="support")
    selected_record = WisdomRecord(
        scope=selected,
        trigger_condition="selected trigger",
        lesson="selected lesson",
        salience=0.8,
        horizon=Horizon.LONG_TERM,
        created_at=now,
        updated_at=now,
    )
    other_record = WisdomRecord(
        scope=other,
        trigger_condition="other trigger",
        lesson="other lesson",
        salience=0.8,
        horizon=Horizon.LONG_TERM,
        created_at=now,
        updated_at=now,
    )
    vector = [0.0] * server.engine._embedder.dimensions
    vector[0] = 1.0
    server.run(server.engine._store.add(selected_record, vector))
    server.run(server.engine._store.add(other_record, vector))

    client = server.app.test_client()
    config = client.get("/api/config").json
    assert config is not None
    csrf_token = config["csrf_token"]
    query = "tenant_id=tenant&app_id=selected&namespace=support"
    listed = client.get(f"/api/memories?{query}")
    rows = listed.json
    assert rows is not None
    assert [row["id"] for row in rows] == [selected_record.id]

    deleted = client.post(
        "/api/memories/delete",
        json={"scope": selected.model_dump(), "ids": [other_record.id]},
        headers={"X-CSRF-Token": csrf_token},
    )
    assert deleted.json == {"deleted": 0}
    assert server.run(server.engine._store.get(other_record.id)) is not None

    server.run(server.engine.close())


def test_documents_ask_clamps_limit_to_25(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from unittest.mock import AsyncMock

    monkeypatch.setenv("MARMA_UI_DB", str(tmp_path / "ui.db"))
    monkeypatch.setenv("MARMA_API_KEY", "test-key")

    from examples.ui import server

    recall = AsyncMock(return_value=[])
    advise = AsyncMock(return_value=None)
    monkeypatch.setattr(server.engine, "recall", recall)
    monkeypatch.setattr(server.engine, "advise", advise)

    client = server.app.test_client()
    denied = client.post(
        "/api/documents/ask",
        json={"question": "refund policy?", "limit": 1000},
    )
    assert denied.status_code == 403
    denied_upload = client.post(
        "/api/documents",
        data={"title": "Injected", "text": "untrusted"},
    )
    assert denied_upload.status_code == 403

    config = client.get("/api/config").json
    assert config is not None
    csrf_token = config["csrf_token"]
    response = client.post(
        "/api/documents/ask",
        json={"question": "refund policy?", "limit": 1000},
        headers={"X-CSRF-Token": csrf_token},
    )
    assert response.status_code == 200
    assert recall.await_args is not None and recall.await_args.kwargs["limit"] == 100
    assert advise.await_args is not None and advise.await_args.kwargs["limit"] == 25
    server.run(server.engine.close())


def test_document_upload_accepts_pdf_and_reports_budget_rejection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MARMA_UI_DB", str(tmp_path / "ui.db"))
    monkeypatch.setenv("MARMA_API_KEY", "test-key")

    from examples.ui import server

    llm = FakeLLM(compiled=CompiledProcedures())
    engine = MarmaEngine(
        store=InMemoryStore(),
        llm=llm,
        embedder=FakeEmbedder({}),
        document_token_limit=15_000,
    )
    monkeypatch.setattr(server, "engine", engine)
    client = server.app.test_client()
    config = client.get("/api/config").json
    assert config is not None
    headers = {"X-CSRF-Token": config["csrf_token"]}
    try:
        rejected = client.post(
            "/api/documents",
            data={"file": (BytesIO(make_pdf("Policy", "More policy")), "rejected.pdf")},
            headers=headers,
        )
        assert rejected.status_code == 400
        rejection = rejected.json
        assert rejection is not None
        assert "above the per-document limit" in rejection["error"]
        assert llm.calls == []

        accepted = client.post(
            "/api/documents",
            data={"file": (BytesIO(make_pdf("", "Policy")), "handbook.pdf")},
            headers=headers,
        )
        assert accepted.status_code == 200
        result = accepted.json
        assert result is not None
        assert result["status"] == "scheduled"
        document = client.get(f"/api/documents/{result['document_id']}").json
        assert document is not None
        assert document["chunks"][0]["section"] == "Page 2"
    finally:
        server.run(engine.close())

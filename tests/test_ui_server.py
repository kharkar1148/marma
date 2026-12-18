from datetime import UTC, datetime

from marma.models import Horizon, Scope, WisdomRecord


def test_memories_api_filters_and_deletes_only_in_selected_scope(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setenv("MARMA_UI_DB", str(tmp_path / "ui.db"))
    monkeypatch.setenv("MARMA_LLM_API_KEY", "test-key")
    monkeypatch.setenv("MARMA_EMBEDDING_API_KEY", "test-key")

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
    csrf_token = client.get("/api/config").json["csrf_token"]
    query = "tenant_id=tenant&app_id=selected&namespace=support"
    listed = client.get(f"/api/memories?{query}")
    assert [row["id"] for row in listed.json] == [selected_record.id]

    deleted = client.post(
        "/api/memories/delete",
        json={"scope": selected.model_dump(), "ids": [other_record.id]},
        headers={"X-CSRF-Token": csrf_token},
    )
    assert deleted.json == {"deleted": 0}
    assert server.run(server.engine._store.get(other_record.id)) is not None

    server.run(server.engine.close())


def test_documents_ask_clamps_limit_to_25(tmp_path, monkeypatch) -> None:
    from unittest.mock import AsyncMock

    monkeypatch.setenv("MARMA_UI_DB", str(tmp_path / "ui.db"))
    monkeypatch.setenv("MARMA_LLM_API_KEY", "test-key")
    monkeypatch.setenv("MARMA_EMBEDDING_API_KEY", "test-key")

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

    csrf_token = client.get("/api/config").json["csrf_token"]
    response = client.post(
        "/api/documents/ask",
        json={"question": "refund policy?", "limit": 1000},
        headers={"X-CSRF-Token": csrf_token},
    )
    assert response.status_code == 200
    assert recall.await_args.kwargs["limit"] == 100
    assert advise.await_args.kwargs["limit"] == 25
    server.run(server.engine.close())

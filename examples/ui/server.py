"""Local test console for marma: a JSON API plus the static frontend in ./frontend.

Run from the repo root:

    poetry run python examples/ui/server.py

Then open http://127.0.0.1:5001

Settings come from envs/.env (or .env at the repo root) when present, otherwise from the
process environment. The SQLite database defaults to data/marma-ui.db; set MARMA_UI_DB to
use a different file (for example, a temporary one for smoke tests).
"""

import asyncio
import os
import threading
from pathlib import Path
from typing import Any

from flask import Flask, jsonify, request, send_from_directory
from sqlalchemy import create_engine as create_sync_engine
from sqlalchemy import select
from sqlalchemy.orm import Session
from werkzeug.exceptions import HTTPException

from marma import EventPayload, MarmaSettings, Scope, create_engine, event_to_text, format_recall
from marma.stores.orm import MemoryRow

ROOT = Path(__file__).resolve().parents[2]
UI_DIR = Path(__file__).resolve().parent
FRONTEND_DIR = UI_DIR / "frontend"
ENV_FILE = next((path for path in (ROOT / "envs" / ".env", ROOT / ".env") if path.exists()), None)
DB_PATH = Path(os.environ.get("MARMA_UI_DB") or ROOT / "data" / "marma-ui.db").expanduser()

DB_PATH.parent.mkdir(parents=True, exist_ok=True)
settings = MarmaSettings(_env_file=ENV_FILE)
engine = create_engine(settings, db_path=DB_PATH)
listing_engine = create_sync_engine(f"sqlite:///{DB_PATH}")

_loop = asyncio.new_event_loop()
threading.Thread(target=_loop.run_forever, daemon=True).start()

app = Flask(__name__, static_folder=str(FRONTEND_DIR), static_url_path="/static")


def run(coro: Any) -> Any:
    return asyncio.run_coroutine_threadsafe(coro, _loop).result()


def body() -> dict[str, Any]:
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        raise ValueError("expected a JSON object body")
    return payload


def parse_scope(payload: dict[str, Any]) -> Scope:
    raw = payload.get("scope") or {}
    return Scope(
        tenant_id=raw.get("tenant_id") or "demo",
        user_id=raw.get("user_id") or None,
        app_id=raw.get("app_id") or None,
        namespace=raw.get("namespace") or "default",
    )


def load_memories(tenant_id: str) -> list[dict[str, Any]]:
    statement = (
        select(MemoryRow)
        .where(MemoryRow.tenant_id == tenant_id)
        .order_by(MemoryRow.created_at.desc())
    )
    with Session(listing_engine) as session:
        rows = session.scalars(statement).all()
        return [
            {
                column.key: getattr(row, column.key)
                for column in MemoryRow.__table__.columns
                if column.key != "embedding"
            }
            for row in rows
        ]


@app.get("/")
def index() -> Any:
    return send_from_directory(FRONTEND_DIR, "index.html")


@app.get("/api/config")
def config() -> Any:
    return jsonify(
        {
            "db_path": str(DB_PATH),
            "llm_model": settings.llm_model,
            "embedding_model": settings.embedding_model,
        }
    )


@app.post("/api/remember")
def remember() -> Any:
    payload = body()
    result = run(engine.remember(parse_scope(payload), str(payload.get("text", ""))))
    return jsonify(result.model_dump())


def parse_event(payload: dict[str, Any]) -> EventPayload:
    event_type = str(payload.get("event_type") or "calendar").strip()
    attendees = payload.get("attendees") or []
    if isinstance(attendees, str):
        attendees = [name.strip() for name in attendees.split(",") if name.strip()]
    return EventPayload(
        scope=parse_scope(payload),
        event_type=event_type,
        title=(payload.get("title") or None),
        description=(payload.get("description") or None),
        location=(payload.get("location") or None),
        attendees=attendees,
        data=payload.get("data") or {},
    )


@app.post("/api/event")
def ingest_event() -> Any:
    event = parse_event(body())
    if not event.title and not event.description and not event.data:
        raise ValueError("an event needs a title, description, or data")
    result = run(engine.ingest_event(event))
    return jsonify(result.model_dump())


@app.post("/api/event/advise")
def advise_event() -> Any:
    event = parse_event(body())
    situation = event_to_text(event)
    sources = run(engine.recall(event.scope, situation, limit=5))
    recommendation = run(engine.advise(event.scope, situation, limit=5))
    return jsonify(
        {
            "situation": situation,
            "recommendation": recommendation.model_dump() if recommendation else None,
            "sources": [hit.model_dump(mode="json") for hit in sources],
            "block": format_recall(sources),
        }
    )


@app.post("/api/recall")
def recall() -> Any:
    payload = body()
    hits = run(
        engine.recall(
            parse_scope(payload),
            str(payload.get("query", "")),
            limit=int(payload.get("limit") or 5),
        )
    )
    return jsonify(
        {
            "hits": [hit.model_dump(mode="json") for hit in hits],
            "block": format_recall(hits),
        }
    )


@app.post("/api/advise")
def advise() -> Any:
    payload = body()
    scope = parse_scope(payload)
    situation = str(payload.get("situation", ""))
    limit = int(payload.get("limit") or 5)

    sources = run(engine.recall(scope, situation, limit=limit))
    recommendation = run(engine.advise(scope, situation, limit=limit))
    return jsonify(
        {
            "recommendation": recommendation.model_dump() if recommendation else None,
            "sources": [hit.model_dump(mode="json") for hit in sources],
            "block": format_recall(sources),
        }
    )


@app.post("/api/consolidate")
def consolidate() -> Any:
    report = run(engine.consolidate(parse_scope(body())))
    return jsonify(report.model_dump())


@app.post("/api/prune")
def prune() -> Any:
    deleted = run(engine.prune(parse_scope(body())))
    return jsonify({"deleted": deleted})


@app.get("/api/memories")
def memories() -> Any:
    tenant_id = request.args.get("tenant_id") or "demo"
    return jsonify(load_memories(tenant_id))


@app.post("/api/memories/delete")
def delete_memories() -> Any:
    payload = body()
    ids = payload.get("ids")
    if ids is None and payload.get("id"):
        ids = [payload["id"]]
    if not isinstance(ids, list) or not ids:
        raise ValueError("expected a non-empty list of memory ids")
    ids = [str(record_id) for record_id in ids if record_id]

    tenant_id = str((payload.get("scope") or {}).get("tenant_id") or "demo")
    scopes: dict[tuple[str, str | None, str | None, str], list[str]] = {}
    with Session(listing_engine) as session:
        statement = select(MemoryRow).where(
            MemoryRow.id.in_(ids), MemoryRow.tenant_id == tenant_id
        )
        for row in session.scalars(statement):
            key = (row.tenant_id, row.user_id, row.app_id, row.namespace)
            scopes.setdefault(key, []).append(row.id)

    deleted = 0
    for (tenant, user, app, namespace), record_ids in scopes.items():
        scope = Scope(tenant_id=tenant, user_id=user, app_id=app, namespace=namespace)
        deleted += run(engine.forget(scope, record_ids))
    return jsonify({"deleted": deleted})


@app.errorhandler(HTTPException)
def http_error(error: HTTPException) -> Any:
    return jsonify(error=error.description), error.code


@app.errorhandler(ValueError)
def value_error(error: ValueError) -> Any:
    return jsonify(error=str(error)), 400


@app.errorhandler(Exception)
def server_error(error: Exception) -> Any:
    return jsonify(error=f"{type(error).__name__}: {error}"), 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5001, debug=False)

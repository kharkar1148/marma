"""Local test console for marma: a JSON API plus the static frontend in ./frontend.

This is a local development and demo tool only. It has no authentication and serves the
local SQLite database directly; do not run it in production or expose it to untrusted
networks.

Run from the repo root:

    poetry run python examples/ui/server.py

Then open http://127.0.0.1:5001

Settings come from envs/.env (or .env at the repo root) when present, otherwise from the
process environment. The SQLite database defaults to data/marma.db; set MARMA_UI_DB to
use a different file (for example, a temporary one for smoke tests).
"""

import asyncio
import hmac
import json
import logging
import os
import secrets
import threading
from pathlib import Path
from typing import Any

from flask import Flask, abort, jsonify, request, send_from_directory, session
from sqlalchemy import create_engine as create_sync_engine
from sqlalchemy import select
from sqlalchemy.orm import Session
from werkzeug.exceptions import HTTPException

from marma import (
    DocumentKind,
    EventPayload,
    MarmaSettings,
    Scope,
    create_engine,
    event_to_text,
    format_recall,
)
from marma.document_files import MAX_PDF_BYTES, read_document_file
from marma.errors import DocumentTokenLimitExceeded, PDFWorkersBusy
from marma.stores.orm import MemoryRow

ROOT = Path(__file__).resolve().parents[2]
UI_DIR = Path(__file__).resolve().parent
FRONTEND_DIR = UI_DIR / "frontend"
ENV_FILE = next((path for path in (ROOT / "envs" / ".env", ROOT / ".env") if path.exists()), None)
DB_PATH = Path(os.environ.get("MARMA_UI_DB") or ROOT / "data" / "marma.db").expanduser()

DB_PATH.parent.mkdir(parents=True, exist_ok=True)
settings = MarmaSettings(_env_file=ENV_FILE)
engine = create_engine(settings, db_path=DB_PATH)
listing_engine = create_sync_engine(f"sqlite:///{DB_PATH}")

_loop = asyncio.new_event_loop()
threading.Thread(target=_loop.run_forever, daemon=True).start()

app = Flask(__name__, static_folder=str(FRONTEND_DIR), static_url_path="/static")
# Identifies this server process so the demo banner expands once per server start.
SERVER_START_ID = secrets.token_urlsafe(8)
app.secret_key = secrets.token_bytes(32)
app.config.update(
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
)


@app.before_request
def require_csrf_token() -> None:
    if request.path.startswith("/api/") and request.method in {"POST", "PUT", "PATCH", "DELETE"}:
        expected = session.get("csrf_token")
        supplied = request.headers.get("X-CSRF-Token", "")
        if not expected or not hmac.compare_digest(supplied, expected):
            abort(403, description="Missing or invalid CSRF token.")


def run(coro: Any) -> Any:
    return asyncio.run_coroutine_threadsafe(coro, _loop).result()


run(engine.resume_pending_documents())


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


def query_scope() -> Scope:
    return parse_scope({"scope": dict(request.args)})


def parse_document_kind(raw: Any) -> DocumentKind:
    value = str(raw or DocumentKind.SOP.value).strip().lower()
    try:
        return DocumentKind(value)
    except ValueError as exc:
        allowed = ", ".join(kind.value for kind in DocumentKind)
        raise ValueError(f"Unsupported document kind {value!r}; choose one of: {allowed}.") from exc


def read_document_upload() -> tuple[Scope, str, str | bytes, str | None, DocumentKind, str | None]:
    if request.is_json:
        payload = body()
        scope = parse_scope(payload)
        text = str(payload.get("text") or "")
        document_key = str(payload.get("document_key") or "").strip() or None
        title = str(payload.get("title") or "").strip()
        if not title and document_key:
            title = document_key.replace("-", " ").replace("_", " ").strip()
        if not title:
            raise ValueError("Document title is required.")
        if not text.strip():
            raise ValueError("Document text is empty.")
        source_uri = str(payload.get("source_uri") or "").strip() or None
        kind = parse_document_kind(payload.get("kind"))
        return scope, title, text, document_key, kind, source_uri

    request.max_content_length = MAX_PDF_BYTES + 256 * 1024
    raw_scope = request.form.get("scope")
    if raw_scope:
        try:
            scope_data = json.loads(raw_scope)
        except json.JSONDecodeError as exc:
            raise ValueError("scope must be valid JSON.") from exc
        if not isinstance(scope_data, dict):
            raise ValueError("scope must be a JSON object.")
    else:
        scope_data = {
            "tenant_id": request.form.get("tenant_id"),
            "user_id": request.form.get("user_id") or None,
            "app_id": request.form.get("app_id") or None,
            "namespace": request.form.get("namespace") or None,
        }
    scope = parse_scope({"scope": scope_data})

    upload = request.files.get("file")
    content: str | bytes = str(request.form.get("text") or "")
    filename = ""
    source_uri: str | None = None
    if upload is not None and upload.filename:
        filename = Path(upload.filename).name
        content = read_document_file(upload.stream, filename)
        source_uri = filename

    stem = Path(filename).stem if filename else ""
    title = (
        str(request.form.get("title") or "").strip()
        or stem.replace("-", " ").replace("_", " ").strip()
    )
    document_key = str(request.form.get("document_key") or "").strip() or stem or None
    if not title:
        raise ValueError("Document title is required.")
    if isinstance(content, str) and not content.strip():
        raise ValueError("Choose a Markdown, text, or PDF file or paste document text.")
    kind = parse_document_kind(request.form.get("kind"))
    return scope, title, content, document_key, kind, source_uri


def _memory_scope_filters(scope: Scope) -> tuple[Any, ...]:
    return (
        MemoryRow.tenant_id == scope.tenant_id,
        MemoryRow.namespace == scope.namespace,
        MemoryRow.app_id.is_(None)
        if scope.app_id is None
        else MemoryRow.app_id == scope.app_id,
        MemoryRow.user_id.is_(None)
        if scope.user_id is None
        else MemoryRow.user_id == scope.user_id,
    )


def load_memories(scope: Scope) -> list[dict[str, Any]]:
    statement = (
        select(MemoryRow)
        .where(*_memory_scope_filters(scope))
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
    csrf_token = session.get("csrf_token")
    if csrf_token is None:
        csrf_token = secrets.token_urlsafe(32)
        session["csrf_token"] = csrf_token
    return jsonify(
        {
            "db_path": str(DB_PATH),
            "llm_model": settings.llm_model,
            "embedding_model": settings.embedding_model,
            "csrf_token": csrf_token,
            "start_id": SERVER_START_ID,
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


@app.get("/api/documents")
def documents_list() -> Any:
    documents = run(engine.list_documents(query_scope()))
    return jsonify([document.model_dump(mode="json") for document in documents])


@app.post("/api/documents")
def documents_ingest() -> Any:
    scope, title, content, document_key, kind, source_uri = read_document_upload()
    result = run(
        engine.schedule_document(
            scope,
            title=title,
            text=content if isinstance(content, str) else None,
            pdf=content if isinstance(content, bytes) else None,
            document_key=document_key,
            kind=kind,
            source_uri=source_uri,
        )
    )
    return jsonify(result.model_dump(mode="json"))


@app.get("/api/documents/<document_id>")
def documents_show(document_id: str) -> Any:
    scope = query_scope()
    document = run(engine.get_document(scope, document_id))
    if document is None:
        abort(404, description="Document not found.")
    chunks = run(engine.list_document_chunks(scope, document_id))
    memories = run(engine.list_document_memories(scope, document_id))
    return jsonify(
        {
            "document": document.model_dump(mode="json"),
            "chunks": [chunk.model_dump(mode="json") for chunk in chunks],
            "memories": [memory.model_dump(mode="json") for memory in memories],
        }
    )


@app.post("/api/documents/delete")
def documents_delete() -> Any:
    payload = body()
    scope = parse_scope(payload)
    document_id = str(payload.get("document_id") or "").strip()
    if not document_id:
        raise ValueError("document_id is required.")
    result = run(engine.forget_document(scope, document_id))
    return jsonify(result.model_dump(mode="json"))


@app.post("/api/documents/ask")
def documents_ask() -> Any:
    payload = body()
    scope = parse_scope(payload)
    question = str(payload.get("question") or payload.get("situation") or "").strip()
    if not question:
        raise ValueError("A question is required.")
    try:
        requested_limit = int(payload.get("limit") or 5)
    except (TypeError, ValueError) as exc:
        raise ValueError("limit must be an integer.") from exc
    limit = max(1, min(requested_limit, 25))
    candidates = run(engine.recall(scope, question, limit=max(limit * 4, 10)))
    document_hits = [
        hit
        for hit in candidates
        if any(item.origin_kind == "document" and item.active for item in hit.evidence)
    ][:limit]
    recommendation = run(engine.advise(scope, question, limit=limit, hits=document_hits))
    return jsonify(
        {
            "question": question,
            "recommendation": recommendation.model_dump() if recommendation else None,
            "sources": [hit.model_dump(mode="json") for hit in document_hits],
            "block": format_recall(document_hits),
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
    return jsonify(load_memories(query_scope()))


@app.post("/api/memories/delete")
def delete_memories() -> Any:
    payload = body()
    ids = payload.get("ids")
    if ids is None and payload.get("id"):
        ids = [payload["id"]]
    if not isinstance(ids, list) or not ids:
        raise ValueError("expected a non-empty list of memory ids")
    ids = [str(record_id) for record_id in ids if record_id]

    scope = parse_scope(payload)
    with Session(listing_engine) as session:
        statement = select(MemoryRow.id).where(
            MemoryRow.id.in_(ids), *_memory_scope_filters(scope)
        )
        record_ids = list(session.scalars(statement))

    deleted = run(engine.forget(scope, record_ids)) if record_ids else 0
    return jsonify({"deleted": deleted})


@app.errorhandler(HTTPException)
def http_error(error: HTTPException) -> Any:
    return jsonify(error=error.description), error.code


@app.errorhandler(ValueError)
@app.errorhandler(DocumentTokenLimitExceeded)
def invalid_input(error: ValueError | DocumentTokenLimitExceeded) -> Any:
    return jsonify(error=str(error)), 400


@app.errorhandler(PDFWorkersBusy)
def pdf_workers_busy(error: PDFWorkersBusy) -> Any:
    return jsonify(error=str(error)), 503


@app.errorhandler(Exception)
def server_error(error: Exception) -> Any:
    return jsonify(error=f"{type(error).__name__}: {error}"), 500


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    logging.getLogger(__name__).warning(
        "marma demo UI is for local development only; do not run it in production."
    )
    app.run(host="127.0.0.1", port=5001, debug=False)

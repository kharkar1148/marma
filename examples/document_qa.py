"""Chunk a text document, store it in marma, and ask questions against it.

it splits a file into memory-sized chunks, stores every chunk at one scope, and then
answers questions from whatever `recall` brings back.

Ingest a document:

    poetry run python examples/document_qa.py ingest docs/notes.md

Ask about everything ingested at that scope (prints an answer, not the raw candidates):

    poetry run python examples/document_qa.py ask "what does it say about retries?"

Add --show-memories to see the recalled chunks behind the answer, or --prompt to get
the raw format_recall() context block instead of an answer.

Other commands: `list` shows the stored memories, `forget` deletes them (use
`forget --all` before re-ingesting the same document from scratch; re-ingesting with
the same path also replaces the previous copy automatically).

Settings come from envs/.env (or .env at the repo root) when present, otherwise from the
process environment. The database defaults to MARMA_DB_PATH (data/marma.db); pass --db to
isolate document experiments in their own file.
"""

import argparse
import asyncio
import hashlib
import json
import re
import sys
import textwrap
from pathlib import Path

from pydantic import BaseModel, Field

from marma import MarmaSettings, RecallHit, Scope, create_engine, format_recall
from marma.engine import MAX_MEMORY_CHARS
from marma.providers import build_llm_provider

ROOT = Path(__file__).resolve().parents[1]
ENV_FILE = next(
    (path for path in (ROOT / "envs" / ".env", ROOT / ".env") if path.exists()), None
)
INDEX_PATH = ROOT / "data" / "document-qa" / "index.json"

# The stored text is prefixed with a "[file | part i/n]" header, so the chunk body must
# stay this far below MAX_MEMORY_CHARS to leave room for it.
HEADER_BUDGET = 80
DEFAULT_CHUNK_SIZE = 400

ANSWER_SYSTEM_PROMPT = """You answer questions strictly from the memories provided by the user.
Each memory comes from a source document and has a trigger (what it is about) and a
lesson (the content). Use only the memories that actually help answer the question and
ignore the rest. If the memories do not contain the answer, say that the document does
not cover it. Put the ids of the memories you relied on in memory_ids."""


class DocumentAnswer(BaseModel):
    answer: str = Field(
        description="Direct answer to the question, from the memories only"
    )
    memory_ids: list[str] = Field(default_factory=list)


# --------------------------------------------------------------------------- chunking


def load_document(path: Path) -> str:
    if not path.exists():
        raise SystemExit(f"No such file: {path}")
    if path.is_dir():
        raise SystemExit(f"{path} is a directory; pass a single text file.")
    if path.suffix.lower() == ".pdf":
        raise SystemExit(
            "PDF input is not supported; convert it first, e.g. `pdftotext in.pdf out.txt`."
        )
    data = path.read_bytes()
    for encoding in ("utf-8", "utf-8-sig", "cp1252"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise SystemExit(f"Could not decode {path} as text.")


def _greedy(pieces: list[str], limit: int, joiner: str) -> list[str]:
    """Pack pieces into lines of at most `limit` characters, joined by `joiner`."""
    lines: list[str] = []
    current = ""
    for piece in pieces:
        if current and len(current) + len(joiner) + len(piece) <= limit:
            current += joiner + piece
        else:
            if current:
                lines.append(current)
            current = piece
    if current:
        lines.append(current)
    return lines


def _atomize(text: str, limit: int) -> list[tuple[str, str]]:
    """Flatten the document into pieces of at most `limit` chars, each tagged with the
    separator that should precede it (paragraph break, line break, or space)."""
    atoms: list[tuple[str, str]] = []
    paragraphs = [block for block in re.split(r"\n\s*\n", text) if block.strip()]
    for paragraph in paragraphs:
        lines = [line.strip() for line in paragraph.split("\n") if line.strip()]
        for line_index, line in enumerate(lines):
            line_joiner = "\n\n" if line_index == 0 else "\n"
            if len(line) <= limit:
                segments = [line]
            else:
                sentences = [s for s in re.split(r"(?<=[.!?])\s+", line) if s] or [line]
                segments = _greedy(sentences, limit, " ")
            for segment_index, segment in enumerate(segments):
                joiner = line_joiner if segment_index == 0 else " "
                if len(segment) <= limit:
                    atoms.append((joiner, segment))
                    continue
                # A single sentence still exceeds the limit: fall back to words, and
                # hard-split any word (a long URL, say) that is itself too long.
                words = segment.split()
                safe = [
                    word[start : start + limit]
                    for word in words
                    for start in range(0, len(word), limit)
                ]
                for piece_index, piece in enumerate(_greedy(safe, limit, " ")):
                    atoms.append((joiner if piece_index == 0 else " ", piece))
    return atoms


def chunk_text(text: str, limit: int) -> list[str]:
    """Split `text` into chunks of at most `limit` characters, breaking on paragraph and
    line boundaries first and sentences only when needed."""
    chunks: list[str] = []
    current = ""
    for joiner, atom in _atomize(text, limit):
        if current and len(current) + len(joiner) + len(atom) <= limit:
            current += joiner + atom
        else:
            if current:
                chunks.append(current)
            current = atom
    if current:
        chunks.append(current)
    return chunks


# ------------------------------------------------------------------------------ index


def _scope_dict(scope: Scope) -> dict[str, str | None]:
    return {
        "tenant_id": scope.tenant_id,
        "user_id": scope.user_id,
        "app_id": scope.app_id,
        "namespace": scope.namespace,
    }


def _index_key(scope: Scope, label: str) -> str:
    payload = json.dumps({"scope": _scope_dict(scope), "label": label}, sort_keys=True)
    return hashlib.sha1(payload.encode()).hexdigest()


def _load_index() -> dict[str, dict]:
    if not INDEX_PATH.exists():
        return {}
    try:
        return json.loads(INDEX_PATH.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}


def _save_index(index: dict[str, dict]) -> None:
    INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    INDEX_PATH.write_text(json.dumps(index, indent=2), encoding="utf-8")


# -------------------------------------------------------------------------- commands


def _settings(args: argparse.Namespace) -> MarmaSettings:
    return MarmaSettings(_env_file=ENV_FILE)


def _scope(args: argparse.Namespace) -> Scope:
    return Scope(
        tenant_id=args.tenant,
        user_id=args.user,
        app_id=args.app,
        namespace=args.namespace,
    )


def _add_common_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--db",
        default=None,
        help="SQLite file to use (default: MARMA_DB_PATH, or data/marma.db)",
    )
    parser.add_argument(
        "--tenant", default="docs", help="scope tenant_id (default: docs)"
    )
    parser.add_argument("--user", default=None, help="scope user_id")
    parser.add_argument("--app", default=None, help="scope app_id")
    parser.add_argument("--namespace", default="default", help="scope namespace")


def _label(path: Path) -> str:
    name = path.name
    return name if len(name) <= 48 else "\u2026" + name[-47:]


def _read_and_chunk(file: str, chunk_size: int) -> tuple[Path, str, list[str]]:
    """Blocking file work, kept out of the async command functions."""
    if not (20 <= chunk_size <= MAX_MEMORY_CHARS - HEADER_BUDGET):
        raise SystemExit(
            f"--chunk-size must be between 20 and "
            f"{MAX_MEMORY_CHARS - HEADER_BUDGET} (the {MAX_MEMORY_CHARS}-character "
            "memory limit minus room for the source header)."
        )
    path = Path(file).expanduser()
    text = load_document(path)
    chunks = chunk_text(text, chunk_size)
    if not chunks:
        raise SystemExit(f"{path} contains no text to ingest.")
    return path, text, chunks


async def cmd_ingest(args: argparse.Namespace) -> None:
    path, text, chunks = _read_and_chunk(args.file, args.chunk_size)

    settings = _settings(args)
    engine = create_engine(settings, db_path=args.db)
    scope = _scope(args)
    label = _label(path)
    total = len(chunks)
    print(
        f"Ingesting {path}: {len(text)} characters -> {total} chunk(s) "
        f"at scope {_scope_dict(scope)}"
    )

    index = _load_index()
    key = _index_key(scope, label)
    if not args.no_replace and key in index:
        removed = await engine.forget(scope, index[key].get("ids", []))
        if removed:
            print(f"Removed {removed} memor(y/ies) from a previous ingest of {label}.")

    stored: list[str] = []
    for position, body in enumerate(chunks, start=1):
        content = f"[{label} | part {position}/{total}]\n{body}"
        if args.via == "lesson":
            result = await engine.remember(scope, content)
            if result.skipped_reason:
                print(f"[{position}/{total}] skipped ({result.skipped_reason})")
                continue
            stored.extend([*result.added, *result.updated, *result.unchanged])
            print(
                f"[{position}/{total}] distilled: {len(result.added)} new, "
                f"{len(result.updated)} updated, {len(result.unchanged)} unchanged, "
                f"{len(result.superseded)} superseded"
            )
        else:
            record = await engine.store_memory(scope, content)
            stored.append(record.id)
            print(
                f"[{position}/{total}] stored {record.id} :: {record.trigger_condition}"
            )

    index[key] = {"scope": _scope_dict(scope), "label": label, "ids": stored}
    _save_index(index)
    print(f"\nDone. {len(stored)} memor(y/ies) stored. Next:")
    print('  poetry run python examples/document_qa.py ask "your question here"')
    await engine.close()


def _print_hits(hits: list[RecallHit], width: int = 88) -> None:
    for rank, hit in enumerate(hits, start=1):
        record = hit.record
        print(f"#{rank}  {record.id}  [{hit.source}, score={hit.score:.3f}]")
        print(
            textwrap.fill(
                record.trigger_condition,
                width=width,
                initial_indent="   when:   ",
                subsequent_indent="          ",
            )
        )
        print(
            textwrap.fill(
                record.lesson,
                width=width,
                initial_indent="   lesson: ",
                subsequent_indent="          ",
            )
        )
        print()


async def cmd_ask(args: argparse.Namespace) -> None:
    settings = _settings(args)
    engine = create_engine(settings, db_path=args.db)
    scope = _scope(args)
    hits = await engine.recall(scope, args.question, limit=args.limit)

    if not hits:
        print("Nothing recalled. Ingest a document first (see `ingest --help`).")
        await engine.close()
        return

    if args.prompt:
        # Raw context block for pasting into another prompt; no answer is generated.
        print(format_recall(hits))
        await engine.close()
        return

    if args.show_memories:
        print(f"Recalled {len(hits)} memor(ies) at scope {_scope_dict(scope)}:\n")
        _print_hits(hits)

    known_ids = {hit.record.id for hit in hits}
    llm = build_llm_provider(settings)
    reply = await llm.extract(
        messages=[
            {"role": "system", "content": ANSWER_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Question: {args.question}\n\n{format_recall(hits)}",
            },
        ],
        response_model=DocumentAnswer,
    )
    print("Answer:")
    print(textwrap.fill(reply.answer, width=88))
    if args.show_memories:
        memory_ids = [
            memory_id for memory_id in reply.memory_ids if memory_id in known_ids
        ]
        print("Used memories: " + (", ".join(memory_ids) if memory_ids else "none"))

    await engine.close()


async def cmd_list(args: argparse.Namespace) -> None:
    settings = _settings(args)
    engine = create_engine(settings, db_path=args.db)
    records = await engine.list_memories(_scope(args))
    if not records:
        print("No active memories at this scope.")
    else:
        _print_hits(
            [
                RecallHit(record=record, score=0.0, source="lexical")
                for record in sorted(records, key=lambda r: r.created_at, reverse=True)
            ]
        )
    await engine.close()


async def cmd_forget(args: argparse.Namespace) -> None:
    settings = _settings(args)
    engine = create_engine(settings, db_path=args.db)
    scope = _scope(args)

    if args.all:
        records = await engine.list_memories(scope)
        removed = await engine.forget(scope, [record.id for record in records])
        index = _load_index()
        scope_dict = _scope_dict(scope)
        index = {
            key: entry
            for key, entry in index.items()
            if entry.get("scope") != scope_dict
        }
        _save_index(index)
        print(f"Removed {removed} memor(ies) at this scope.")
    elif args.ids:
        removed = await engine.forget(scope, args.ids)
        print(f"Removed {removed} of {len(args.ids)} id(s).")
    else:
        raise SystemExit("Pass memory ids or --all.")

    await engine.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Chunk a text document into marma and ask questions against it.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "examples:\n"
            "  poetry run python examples/document_qa.py ingest docs/notes.md\n"
            "  poetry run python examples/document_qa.py ask "
            '"what does the document say about retries?"\n'
            "  poetry run python examples/document_qa.py ask "
            '"what does the document say about retries?" --show-memories\n'
            "  poetry run python examples/document_qa.py list\n"
            "  poetry run python examples/document_qa.py forget --all\n"
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest = subparsers.add_parser(
        "ingest", help="chunk a document and store every chunk"
    )
    ingest.add_argument(
        "file", help="path to a UTF-8 text document (.md, .txt, .rst, ...)"
    )
    ingest.add_argument(
        "--chunk-size",
        type=int,
        default=DEFAULT_CHUNK_SIZE,
        help=(
            f"maximum characters per chunk (default: {DEFAULT_CHUNK_SIZE}, "
            f"max: {MAX_MEMORY_CHARS - HEADER_BUDGET})"
        ),
    )
    ingest.add_argument(
        "--via",
        choices=("explicit", "lesson"),
        default="explicit",
        help=(
            "explicit: store each chunk verbatim via store_memory (default); "
            "lesson: distill chunks into trigger->lesson pairs via remember"
        ),
    )
    ingest.add_argument(
        "--no-replace",
        action="store_true",
        help="keep memories from a previous ingest of the same file instead of replacing them",
    )
    _add_common_flags(ingest)
    ingest.set_defaults(func=cmd_ingest)

    ask = subparsers.add_parser(
        "ask", help="recall memories and answer a question with the LLM"
    )
    ask.add_argument("question", help="the question to ask")
    ask.add_argument(
        "--limit", type=int, default=5, help="memories to recall (default: 5)"
    )
    ask.add_argument(
        "--show-memories",
        action="store_true",
        help="print the recalled memories and the ids the answer relied on, above the answer",
    )
    ask.add_argument(
        "--prompt",
        action="store_true",
        help="print only the format_recall() context block instead of answering (for "
        "pasting into another system prompt)",
    )
    _add_common_flags(ask)
    ask.set_defaults(func=cmd_ask)

    listing = subparsers.add_parser("list", help="list stored memories at this scope")
    _add_common_flags(listing)
    listing.set_defaults(func=cmd_list)

    forget = subparsers.add_parser("forget", help="delete memories at this scope")
    forget.add_argument("ids", nargs="*", help="memory ids to delete")
    forget.add_argument(
        "--all", action="store_true", help="delete every memory at this scope"
    )
    _add_common_flags(forget)
    forget.set_defaults(func=cmd_forget)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    try:
        asyncio.run(args.func(args))
    except KeyboardInterrupt:
        sys.exit(130)


if __name__ == "__main__":
    main()

# Working on Marma

Marma is an async Python library that distills conversations, events, and documents into
reusable memories. It includes a CLI, an optional MCP server, and a local demo UI.

## Development

Use Python 3.13 or newer and install development dependencies with `poetry install --with dev`.
Run commands from the repository root.

| Command | Purpose |
| --- | --- |
| `poetry run pytest tests/test_engine.py` | Run a focused test module. Substitute the path for the code you changed. |
| `make check` | Run Ruff, strict mypy, and the full pytest suite. |
| `make eval` | Run deterministic replay evaluations without API credentials. |
| `make run-ui` | Start the local demo UI. Use `make env` to create `envs/.env` from the template if needed. |

Use the Ruff and mypy settings in `pyproject.toml`. Reuse the provider fakes in `tests/fakes.py`
for offline tests. The shared `store` fixture in `tests/conftest.py` exercises both in-memory
and SQLite backends. Run replay evaluations when changes affect prompts, reconciliation,
retrieval, or ranking. Keep credentials in the local environment or `envs/.env`.

## Where to make changes

- `marma/engine.py` coordinates memory operations and document processing. Keep provider and
  storage dependencies behind the interfaces in `marma/protocols.py`, and wire concrete
  implementations in `marma/factory.py`.
- `marma/providers/` contains the OpenAI and LiteLLM adapters. `marma/stores/` contains the
  in-memory and SQLite implementations. For SQLite schema changes, update the ORM mappings
  and add an Alembic revision in `marma/stores/migrations/versions/` so existing databases can upgrade.
- `marma/cli.py` and `marma/mcp/server.py` are the CLI and MCP entry points. The demo UI lives
  in `examples/ui/`. Route shared behavior through the engine.
- Preserve `Scope` semantics when changing reads or writes. Consult the
  [architecture guide](docs/architecture.md) for the scope rules of each pipeline.

For user-facing changes, check the relevant examples and guides in `README.md` and `docs/`.

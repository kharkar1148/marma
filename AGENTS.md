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

## Security and API cost checklist

Before finishing a change, apply the relevant checks:

- [ ] **Dependencies.** Reuse existing dependencies when they meet the need. When adding or
  updating a package, choose a maintained, up-to-date release compatible with Marma. Check
  advisories for the resolved versions, including transitive dependencies introduced or changed
  by the update. Update `poetry.lock` through Poetry and review the lockfile diff for unexpected
  packages or sources. Flag any known vulnerability you cannot resolve within the change.
- [ ] **Secrets and data.** Read credentials from the environment, keep `envs/.env` out of version
  control, and use the minimum permissions needed. Keep credentials and sensitive conversation,
  document, and memory contents out of logs, errors, traces, and test fixtures. Send providers
  only the data the operation requires and keep TLS certificate verification enabled.
- [ ] **Inputs and access.** Treat CLI, UI, MCP, document, and model inputs as untrusted. Validate
  shapes, sizes, and paths before use. Preserve `Scope` boundaries on reads and writes. Use
  parameterized database queries and avoid shell interpolation and unsafe deserialization. Keep
  authorization and tool permissions in application code so instructions inside documents or model
  output cannot grant access or trigger privileged actions.
- [ ] **API spending.** Give billable workflows explicit limits for input size, output tokens where
  supported, total requests, and in-flight concurrency. Count retries, fan-out, and fallback calls
  toward the operation's limits. Set timeouts and cap retries with backoff for transient failures.
  Stop when a limit is reached and report it clearly. For recurring or bulk jobs, also enforce an
  aggregate usage or spending cap across runs. Reuse an existing cap when it covers the workflow.
- [ ] **Verification.** Use provider fakes or replay evaluations to check relevant failure cases,
  such as exhausted request budgets, timeouts, rate limits, and cross-scope access. Keep routine
  tests offline. Before making billable verification calls, confirm that live calls are authorized
  and set a run limit.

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

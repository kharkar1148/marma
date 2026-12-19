# MCP server

`marma` ships with a local [Model Context Protocol](https://modelcontextprotocol.io) server
so MCP-capable agents can use long-term memory without custom integration. The server runs
over stdio and exposes recall, write, advice, and maintenance operations as tools.

One server process serves **one scope**. Run a separate entry per agent or user and pass a
different set of `MARMA_MCP_*` environment variables in each host config.

## Install

Install the package with the `mcp` extra:

```bash
# from a release tag
pip install "marma[mcp] @ git+https://github.com/kharkar1148/marma.git@v0.1.1"

# or from a local checkout
pip install -e ".[mcp]"
```

This installs the `marma-mcp` entry point. You can also run the module directly with
`python -m marma.mcp`, which is useful when the entry point is not on `PATH`.

## Configure

The server reads the same settings as the library (`MARMA_PROVIDER`, `MARMA_API_KEY`,
`MARMA_BASE_URL`, `MARMA_LLM_MODEL`, `MARMA_EMBEDDING_MODEL`,
`MARMA_EMBEDDING_DIMENSIONS`, `MARMA_DOCUMENT_TOKEN_LIMIT`, `MARMA_DB_PATH`) plus these
scope defaults:

| Variable | Purpose | Default |
| --- | --- | --- |
| `MARMA_MCP_TENANT_ID` | Tenant that owns this server's memories | `default` |
| `MARMA_MCP_USER_ID` | Optional user id | unset |
| `MARMA_MCP_APP_ID` | Optional app id, for example `opencode` | unset |
| `MARMA_MCP_NAMESPACE` | Namespace within the scope | `default` |

`MARMA_DB_PATH` defaults to `data/marma.db` under the server's working directory. Use an
absolute path in host configs, because the host may launch the server from a different
working directory.

The MCP config printed by `marma init` includes the non-secret provider settings
(`MARMA_PROVIDER`, `MARMA_BASE_URL`, model names, and embedding dimensions) as well as the
scope, so the server uses the same provider and models you configured. Memory text,
queries, and ingested document content are sent to that provider; see the
[README's data notice](../README.md#data-license-and-disclaimer) before ingesting
sensitive or regulated material.

## Tools

| Tool | What it does |
| --- | --- |
| `recall` | Search memory for lessons relevant to a situation. Returns a ready-to-inject `context` block plus structured hits. |
| `list_memories` | List active memories in the configured scope. |
| `advise` | Synthesize a recommendation from recalled lessons. |
| `remember` | Distill a lesson from text describing something that happened. Salience filtering may skip routine text. |
| `store_memory` | Save something the user explicitly asked to keep. Never dropped. |
| `ingest_event` | Send a structured app event through the same pipeline. |
| `ingest_document` | Schedule an independent document source; poll `list_documents` for status and processing stats. Repeated content is processed again and reconciled with existing memories. |
| `list_documents` | List document sources in the configured scope, including status, rule counts, and processing stats. |
| `read_source` | Read a cited document chunk by document id and chunk id. |
| `forget` | Delete memories by id. Destructive. |
| `consolidate` | Expire, merge near-duplicates, and decay stale memories. |
| `prune` | Remove old expired, superseded, and retired memories. Destructive. |

The server sends its workflow guidance to the host as MCP instructions: recall before
acting, remember only durable outcomes, and use `store_memory` for explicit requests.

Document-backed procedures are cited on `recall` hits. The `recall` result includes the
formatted `context` block and structured hits with evidence (`document_id`, `chunk_id`,
`quote`, `section`, `document_title`). Use `read_source` to read the cited passage, and
`list_documents` to inspect sources the server has ingested. MCP `ingest_document` accepts
text only; use the CLI (`marma docs add|list|show|remove`) for files, folders, and
`forget_document`.

## Host configuration

### OpenCode (V2)

Add the server under `mcp.servers` in `opencode.jsonc`, or use `opencode mcp add`:

```jsonc
{
  "$schema": "https://opencode.ai/config.json",
  "mcp": {
    "servers": {
      "marma": {
        "type": "local",
        "command": ["marma-mcp"],
        "environment": {
          "MARMA_API_KEY": "{env:MARMA_API_KEY}",
          "MARMA_DB_PATH": "/Users/you/.local/share/marma/memory.db",
          "MARMA_MCP_TENANT_ID": "you",
          "MARMA_MCP_APP_ID": "opencode"
        }
      }
    }
  }
}
```

If `marma-mcp` is not on `PATH`, use the interpreter from the environment where marma is
installed:

```jsonc
"command": ["/path/to/venv/bin/python", "-m", "marma.mcp"]
```

### Claude Desktop

Edit `~/Library/Application Support/Claude/claude_desktop_config.json` on macOS or
`%APPDATA%\Claude\claude_desktop_config.json` on Windows:

```json
{
  "mcpServers": {
    "marma": {
      "command": "/path/to/venv/bin/python",
      "args": ["-m", "marma.mcp"],
      "env": {
        "MARMA_API_KEY": "your-marma-api-key",
        "MARMA_DB_PATH": "/Users/you/.local/share/marma/memory.db",
        "MARMA_MCP_TENANT_ID": "you",
        "MARMA_MCP_APP_ID": "claude"
      }
    }
  }
}
```

### Cursor

Add `.cursor/mcp.json` in the project or the global Cursor MCP config:

```json
{
  "mcpServers": {
    "marma": {
      "command": "marma-mcp",
      "env": {
        "MARMA_API_KEY": "your-marma-api-key",
        "MARMA_DB_PATH": "/Users/you/.local/share/marma/memory.db",
        "MARMA_MCP_TENANT_ID": "you",
        "MARMA_MCP_APP_ID": "cursor"
      }
    }
  }
}
```

## Operational notes

- Back up the SQLite file before using `forget` or `prune`.
- Logs are written to stderr; stdout is the MCP wire.
- A server process holds the database open for its lifetime. Point all agents that should
  share memories at the same absolute `MARMA_DB_PATH` with the same scope; use separate
  paths or scopes for isolation.
- If required configuration is missing (for example `MARMA_API_KEY` with the `openai` provider and no `MARMA_BASE_URL`), the server exits at startup with a configuration error instead of failing on the first tool call. Keyless endpoints can omit the key.

## Development

```bash
poetry install --with dev
poetry run pytest tests/test_mcp_server.py
poetry run marma-mcp   # starts a stdio server; it waits for a host
```

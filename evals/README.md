# marma evals

The eval harness measures five behavior layers of `marma`:

| Suite | What it checks |
| --- | --- |
| `extraction` | `remember()` turns text into the expected specific and generic lessons |
| `reconciliation` | repeated or corrected memories produce the right `ADD` / `UPDATE` / `SUPERSEDE` / `NOOP` state |
| `documents` | document v1→v2 ingestion supersedes changed rules, retires removed rules, and cites the current version |
| `recall` | the right memories are retrieved, ranked, scoped, and never expired or superseded |
| `advice` | `advise()` cites the right memories and recommends the right action |

## Quick start

```bash
# Deterministic replay. No API key needed.
python -m evals run --suite all --mode replay

# Same via make
make eval

# Live run against the configured OpenAI-compatible endpoint
python -m evals run --suite all --mode live

# Record new replay cassettes from a live model
python -m evals run --suite all --mode record
```

Replay mode uses committed cassettes for structured LLM responses and a
deterministic hashing embedder. It is a regression check for the engine and
harness, not a measurement of model quality. Live mode calls the real LLM and
embedding endpoint, so it measures model quality.

## API keys

| Mode | Key needed | Why |
| --- | --- | --- |
| `replay` | No | LLM responses come from cassettes; embeddings use the offline hasher |
| `live` | Yes | Calls the configured LLM and embedding endpoints |
| `record` | Yes | Calls the live LLM once and writes cassettes |

`MarmaSettings` reads `OPENAI_API_KEY`, or the split overrides
`MARMA_LLM_API_KEY` and `MARMA_EMBEDDING_API_KEY`. Point
`MARMA_LLM_BASE_URL` / `MARMA_EMBEDDING_BASE_URL` at a local OpenAI-compatible
server to avoid an OpenAI key.

## Datasets

Each suite has a JSONL file under `evals/datasets/`. One scenario per line.

### Recall

```json
{
  "id": "refund-approval-recall",
  "scope": {"tenant_id": "acme"},
  "memories": [
    {"key": "refund-policy", "trigger_condition": "issuing a refund over $500",
     "lesson": "get manager approval", "salience": 0.8}
  ],
  "queries": [
    {"query": "customer wants a large refund", "limit": 5,
     "relevant": ["refund-policy"], "forbidden": [], "top": "refund-policy"}
  ]
}
```

`relevant` and `forbidden` refer to seed `key` values. Memories are inserted
directly through `MemoryStore.add()`, so recall cases do not spend LLM calls on
setup.

### Reconciliation

```json
{
  "id": "repeat-observation-update",
  "memories": [
    {"key": "m1", "trigger_condition": "deploy fails on staging",
     "lesson": "run migrations first"}
  ],
  "steps": [
    {"text": "The staging deploy failed again because migrations were skipped.",
     "expect": {"added": 0, "updated": ["m1"]}}
  ],
  "final": [{"key": "m1", "status": "active", "reinforcement_count_gte": 1}]
}
```

Seed record IDs are set to their `key`, which lets replay cassettes refer to
stable targets such as `m1`. Use `new_key` (and `new_generic_key`) on a step to
register records that were just added by `remember()`.

### Extraction

```json
{
  "id": "meeting-followup",
  "input": "Alice said the deploy is blocked until Bob approves the migration.",
  "expected": [
    {"trigger_condition": "deploy blocked pending approval",
     "lesson": "ask Bob to approve the migration before deploying"}
  ],
  "forbidden": ["schedule a dentist appointment"]
}
```

Expected and actual pairs are matched greedily with a token-overlap threshold.

### Advice

```json
{
  "id": "refund-advice",
  "memories": [
    {"key": "refund-policy", "trigger_condition": "issuing a refund over $500",
     "lesson": "get manager approval"}
  ],
  "situation": "A customer is asking for a $900 refund right now.",
  "expected_memory_keys": ["refund-policy"],
  "rubric": "The recommendation must say manager approval is required."
}
```

Citation precision and recall are always checked. The rubric is only scored when
`--judge-model` is passed and the mode is `live`.

## Cassettes

Replay cassettes live in `evals/recordings/default/<case-id>.json`. A cassette is
an ordered list of structured LLM responses:

```json
{
  "case_id": "meeting-followup",
  "calls": [
    {"response_model": "ExtractionResult", "response": {"candidates": []}}
  ]
}
```

Calls are replayed in order and validated against the requested response model.
If a cassette includes `prompt_sha256`, the harness records a warning when the
prompt changes. The committed default cassettes are hand-authored golden
responses so replay runs are deterministic and offline. `--mode record` replaces
them with real model responses.

## CLI

```bash
python -m evals run --suite all --mode replay
python -m evals run --suite recall,reconciliation --mode live --models gpt-6-luna,gpt-4.1-mini
python -m evals run --suite extraction --case meeting-followup --mode replay
python -m evals run --suite advice --mode live --judge-model gpt-6-luna
python -m evals compare evals/results/<first> evals/results/<second>
```

Useful flags:

- `--suite all|extraction|reconciliation|documents|recall|advice`
- `--case <id>` (repeatable)
- `--mode replay|live|record`
- `--model`, `--models`, `--embedding-model`, `--embedder hash|openai`
- `--judge-model`
- `--cassette-dir`, `--results-dir`, `--config`
- `--fail-under suite.metric=value`
- `--no-report`

## Thresholds

`evals/config.toml` defines pass/fail thresholds. `forbidden_rate` is the only
metric where lower is better. Runs exit non-zero when a threshold or a case
fails.

Generated reports are written to `evals/results/<timestamp>-<model>-<mode>/`:

- `summary.json` — per-case and aggregate metrics
- `report.md` — human-readable summary and failure list

"""Conservative token estimates used to enforce per-document LLM budgets."""

import json
from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import BaseModel

DEFAULT_DOCUMENT_TOKEN_LIMIT = 1_000_000
MAX_DOCUMENT_COMPLETION_TOKENS_PER_CALL = 8192


def estimate_prompt_tokens(
    messages: Sequence[Mapping[str, str]],
    response_model: type[BaseModel],
) -> int:
    """Reserve a conservative upper bound for input tokens.

    OpenAI-compatible BPE tokenizers cannot emit more tokens than input bytes.
    Counting serialized message and JSON-schema bytes, plus framing overhead,
    therefore errs high and lets us bound each request before dispatch without
    relying on a model-specific tokenizer mapping.
    """
    payload: dict[str, Any] = {
        "messages": [dict(message) for message in messages],
        "response_format": {
            "name": response_model.__name__,
            "strict": True,
            "schema": response_model.model_json_schema(),
        },
    }
    serialized = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return len(serialized.encode("utf-8")) + 512


def estimate_embedding_tokens(texts: Sequence[str]) -> int:
    """Reserve a byte-count upper bound for embedding input tokens."""
    serialized = json.dumps(list(texts), ensure_ascii=False, separators=(",", ":"))
    return len(serialized.encode("utf-8")) + 32

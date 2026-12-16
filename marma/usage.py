"""Per-operation usage tracking for document processing.

The engine installs a sink in a context variable for the duration of an LLM call.
Providers that know token usage (for example OpenAI) report it to the active sink,
which keeps concurrent background documents isolated from each other.
"""

from contextvars import ContextVar, Token

from marma.models import DocumentProcessingStats

_USAGE_SINK: ContextVar[DocumentProcessingStats | None] = ContextVar(
    "marma_usage_sink", default=None
)


def usage_sink_active() -> bool:
    """Whether the current operation is tracking document token usage."""
    return _USAGE_SINK.get() is not None


def set_usage_sink(stats: DocumentProcessingStats) -> Token[DocumentProcessingStats | None]:
    return _USAGE_SINK.set(stats)


def reset_usage_sink(token: Token[DocumentProcessingStats | None]) -> None:
    _USAGE_SINK.reset(token)


def record_llm_usage(
    *,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    total_tokens: int = 0,
) -> None:
    """Add token counts to the active usage sink, if any."""
    sink = _USAGE_SINK.get()
    if sink is None:
        return
    sink.prompt_tokens += prompt_tokens
    sink.completion_tokens += completion_tokens
    sink.total_tokens += total_tokens or (prompt_tokens + completion_tokens)


def record_embedding_usage(*, prompt_tokens: int = 0, total_tokens: int = 0) -> None:
    """Add embedding input-token usage to the active document budget."""
    sink = _USAGE_SINK.get()
    if sink is None:
        return
    used = total_tokens or prompt_tokens
    sink.embedding_tokens += used
    sink.total_tokens += used

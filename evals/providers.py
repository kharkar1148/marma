"""LLM and embedding providers used by the evaluation harness."""

import hashlib
import json
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, cast

from pydantic import BaseModel

from marma.embedders import HashingEmbedder
from marma.errors import MarmaError
from marma.protocols import EmbeddingProvider, LLMProvider
from marma.providers import build_embedding_provider, build_llm_provider
from marma.settings import MarmaSettings


def _prompt_hash(messages: Sequence[Mapping[str, str]]) -> str:
    payload = json.dumps([dict(message) for message in messages], sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class ReplayLLM:
    """Replays recorded structured LLM responses for one case."""

    def __init__(self, case_id: str, cassette_dir: Path) -> None:
        self._case_id = case_id
        self._path = cassette_dir / f"{case_id}.json"
        self._index = 0
        self._calls: list[dict[str, Any]] | None = None
        self._prompt_mismatches: list[str] = []

    def _load(self) -> list[dict[str, Any]]:
        if not self._path.exists():
            raise MarmaError(
                f"Missing replay cassette {self._path}. "
                "Run `python -m evals run --mode record` to create it."
            )
        loaded = json.loads(self._path.read_text())
        if not isinstance(loaded, dict):
            raise MarmaError(f"Cassette {self._path} must contain a JSON object")
        payload = cast(dict[str, Any], loaded)
        calls = payload.get("calls", [])
        if not isinstance(calls, list):
            raise MarmaError(f"Cassette {self._path} has a non-list 'calls' field")
        return cast(list[dict[str, Any]], calls)

    @property
    def prompt_mismatches(self) -> list[str]:
        return self._prompt_mismatches

    async def extract[T: BaseModel](
        self,
        *,
        messages: Sequence[Mapping[str, str]],
        response_model: type[T],
        max_completion_tokens: int | None = None,
    ) -> T:
        if self._calls is None:
            self._calls = self._load()
        if self._index >= len(self._calls):
            raise MarmaError(
                f"Cassette {self._path} ran out of calls after {self._index} response(s); "
                f"wanted {response_model.__name__}"
            )
        call = self._calls[self._index]
        self._index += 1
        recorded_model = call.get("response_model")
        if recorded_model != response_model.__name__:
            raise MarmaError(
                f"Cassette {self._path} call {self._index - 1} recorded "
                f"{recorded_model!r}, but the engine requested {response_model.__name__!r}"
            )
        recorded_hash = call.get("prompt_sha256")
        if recorded_hash is not None and recorded_hash != _prompt_hash(messages):
            self._prompt_mismatches.append(
                f"{self._path.name} call {self._index - 1} prompt hash differs from cassette"
            )
        return response_model.model_validate(call.get("response", {}))


class RecordingLLM:
    """Wraps a live provider and writes every structured response to a cassette."""

    def __init__(self, case_id: str, cassette_dir: Path, inner: LLMProvider) -> None:
        self._case_id = case_id
        self._path = cassette_dir / f"{case_id}.json"
        self._inner = inner
        self._calls: list[dict[str, Any]] = []

    async def extract[T: BaseModel](
        self,
        *,
        messages: Sequence[Mapping[str, str]],
        response_model: type[T],
        max_completion_tokens: int | None = None,
    ) -> T:
        response = await self._inner.extract(
            messages=messages,
            response_model=response_model,
            max_completion_tokens=max_completion_tokens,
        )
        self._calls.append(
            {
                "response_model": response_model.__name__,
                "prompt_sha256": _prompt_hash(messages),
                "messages": [dict(message) for message in messages],
                "response": response.model_dump(mode="json"),
            }
        )
        return response

    def save(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"case_id": self._case_id, "calls": self._calls}
        self._path.write_text(json.dumps(payload, indent=2) + "\n")


@dataclass
class UsageStats:
    llm_calls: int = 0
    embedding_calls: int = 0
    embedded_texts: int = 0
    elapsed_seconds: float = 0.0


class InstrumentedLLM:
    def __init__(self, inner: LLMProvider, stats: UsageStats) -> None:
        self._inner = inner
        self._stats = stats

    async def extract[T: BaseModel](
        self,
        *,
        messages: Sequence[Mapping[str, str]],
        response_model: type[T],
        max_completion_tokens: int | None = None,
    ) -> T:
        started = time.perf_counter()
        try:
            return await self._inner.extract(
                messages=messages,
                response_model=response_model,
                max_completion_tokens=max_completion_tokens,
            )
        finally:
            self._stats.llm_calls += 1
            self._stats.elapsed_seconds += time.perf_counter() - started


class InstrumentedEmbedder:
    def __init__(self, inner: EmbeddingProvider, stats: UsageStats) -> None:
        self._inner = inner
        self._stats = stats

    @property
    def dimensions(self) -> int:
        return self._inner.dimensions

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        started = time.perf_counter()
        try:
            return await self._inner.embed(texts)
        finally:
            self._stats.embedding_calls += 1
            self._stats.embedded_texts += len(texts)
            self._stats.elapsed_seconds += time.perf_counter() - started


@dataclass
class ProviderBundle:
    llm: LLMProvider
    embedder: EmbeddingProvider
    embedding_model: str
    embedding_dimensions: int
    stats: UsageStats = field(default_factory=UsageStats)
    recorder: RecordingLLM | None = None
    replay: ReplayLLM | None = None

    def finalize(self) -> None:
        if self.recorder is not None:
            self.recorder.save()


EmbedderChoice = Literal["hash", "openai"]
ProviderMode = Literal["replay", "live", "record"]


def build_providers(
    *,
    case_id: str,
    mode: ProviderMode,
    settings: MarmaSettings,
    cassette_dir: Path,
    embedder_choice: EmbedderChoice,
) -> ProviderBundle:
    stats = UsageStats()

    if mode == "replay":
        replay = ReplayLLM(case_id, cassette_dir)
        embedder: EmbeddingProvider = HashingEmbedder()
        return ProviderBundle(
            llm=InstrumentedLLM(replay, stats),
            embedder=InstrumentedEmbedder(embedder, stats),
            embedding_model=f"hash-{embedder.dimensions}",
            embedding_dimensions=embedder.dimensions,
            stats=stats,
            replay=replay,
        )

    live_llm = build_llm_provider(settings)
    recorder: RecordingLLM | None = None
    llm: LLMProvider = live_llm
    if mode == "record":
        recorder = RecordingLLM(case_id, cassette_dir, live_llm)
        llm = recorder

    if embedder_choice == "openai":
        embedder = build_embedding_provider(settings)
        embedding_model = settings.embedding_model
    else:
        embedder = HashingEmbedder()
        embedding_model = f"hash-{embedder.dimensions}"

    return ProviderBundle(
        llm=InstrumentedLLM(llm, stats),
        embedder=InstrumentedEmbedder(embedder, stats),
        embedding_model=embedding_model,
        embedding_dimensions=embedder.dimensions,
        stats=stats,
        recorder=recorder,
    )

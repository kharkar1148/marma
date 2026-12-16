from collections.abc import Mapping, Sequence
from pathlib import Path

from pydantic import BaseModel

from evals.providers import RecordingLLM, ReplayLLM
from marma.reconciliation import ExtractionResult


class FakeLLM:
    def __init__(self, response: BaseModel) -> None:
        self.response = response

    async def extract[T: BaseModel](
        self,
        *,
        messages: Sequence[Mapping[str, str]],
        response_model: type[T],
        max_completion_tokens: int | None = None,
    ) -> T:
        assert response_model is type(self.response)
        return self.response


async def test_recording_then_replay_roundtrips(tmp_path: Path) -> None:
    response = ExtractionResult(candidates=[])
    recorder = RecordingLLM("case", tmp_path, FakeLLM(response))
    messages: list[dict[str, str]] = [{"role": "user", "content": "hello"}]
    recorded = await recorder.extract(messages=messages, response_model=ExtractionResult)
    recorder.save()

    assert recorded == response
    assert (tmp_path / "case.json").exists()

    replay = ReplayLLM("case", tmp_path)
    replayed = await replay.extract(messages=messages, response_model=ExtractionResult)
    assert replayed == response
    assert replay.prompt_mismatches == []


async def test_replay_warns_on_prompt_change(tmp_path: Path) -> None:
    response = ExtractionResult(candidates=[])
    recorder = RecordingLLM("case", tmp_path, FakeLLM(response))
    await recorder.extract(
        messages=[{"role": "user", "content": "before"}],
        response_model=ExtractionResult,
    )
    recorder.save()

    replay = ReplayLLM("case", tmp_path)
    await replay.extract(
        messages=[{"role": "user", "content": "after"}],
        response_model=ExtractionResult,
    )
    assert len(replay.prompt_mismatches) == 1

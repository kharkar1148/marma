"""Command-line entry point for the evaluation harness."""

import argparse
import asyncio
import json
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

from evals.judge import LLMJudge
from evals.loader import (
    CASSETTE_DIR,
    CONFIG_PATH,
    DATASETS_DIR,
    RESULTS_DIR,
    flatten_thresholds,
    load_cases,
    load_config,
)
from evals.providers import ProviderBundle, build_providers
from evals.report import apply_thresholds, print_summary, write_reports
from evals.schema import RunResult, SuiteResult
from evals.suites import CASE_TYPES, SUITE_NAMES, SuiteName, run_case
from marma.errors import MarmaError
from marma.settings import MarmaSettings


def _parse_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def _selected_suites(value: str) -> list[SuiteName]:
    if value == "all":
        return list(SUITE_NAMES)
    requested = _parse_csv(value)
    unknown = sorted(set(requested) - set(SUITE_NAMES))
    if unknown:
        raise SystemExit(f"unknown suites: {', '.join(unknown)}")
    return [name for name in SUITE_NAMES if name in requested]


def _sanitize(value: str) -> str:
    return "".join(char if char.isalnum() or char in "-_." else "-" for char in value)


def _parse_clock(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return parsed.astimezone(UTC)


def _settings_for(
    settings: MarmaSettings, model: str | None, embedding_model: str | None
) -> MarmaSettings:
    updates: dict[str, Any] = {}
    if model is not None:
        updates["llm_model"] = model
    if embedding_model is not None:
        updates["embedding_model"] = embedding_model
    return settings.model_copy(update=updates) if updates else settings


async def _run_single_model(
    *,
    model: str | None,
    args: argparse.Namespace,
    config: dict[str, Any],
    thresholds: dict[str, float],
    suites: list[SuiteName],
    cassette_dir: Path,
) -> RunResult:
    defaults = config.get("defaults", {})
    clock = _parse_clock(str(defaults.get("clock", "2026-01-01T00:00:00Z")))
    settings = _settings_for(
        MarmaSettings(),
        model if model is not None else str(defaults.get("llm_model", "gpt-6-luna")),
        args.embedding_model or defaults.get("embedding_model"),
    )
    embedder_choice = args.embedder
    if embedder_choice is None:
        embedder_choice = "openai" if args.mode == "live" else "hash"

    judge: LLMJudge | None = None
    if args.judge_model and args.mode == "live":
        judge_settings = settings.model_copy(update={"llm_model": args.judge_model})
        from marma.providers import build_llm_provider

        judge = LLMJudge(build_llm_provider(judge_settings))

    run = RunResult(
        model=model if model is not None else settings.llm_model,
        embedding_model=(
            settings.embedding_model if embedder_choice == "openai" else "hash-256"
        ),
        mode=args.mode,
        thresholds=thresholds,
    )

    selected_cases = set(args.case or [])
    for suite_name in suites:
        dataset = DATASETS_DIR / f"{suite_name}.jsonl"
        cases = load_cases(dataset, CASE_TYPES[suite_name])
        if selected_cases:
            cases = [case for case in cases if case.id in selected_cases]
        suite_result = SuiteResult(suite=suite_name)
        for case in cases:
            with tempfile.TemporaryDirectory(
                prefix=f"marma-eval-{suite_name}-"
            ) as temp_dir:
                providers: ProviderBundle = build_providers(
                    case_id=case.id,
                    mode=args.mode,
                    settings=settings,
                    cassette_dir=cassette_dir,
                    embedder_choice=embedder_choice,
                )
                try:
                    case_result = await run_case(
                        suite_name,
                        case,
                        providers=providers,
                        tmp_path=Path(temp_dir),
                        clock=clock,
                        judge=judge,
                    )
                finally:
                    providers.finalize()
                suite_result.cases.append(case_result)
        run.suites.append(suite_result)
    apply_thresholds(run)
    return run


def _results_directory(base: Path, run: RunResult, index: int) -> Path:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    model = _sanitize(run.model or "default")
    suffix = f"-{index}" if index else ""
    return base / f"{stamp}-{model}-{run.mode}{suffix}"


async def _run_command(args: argparse.Namespace) -> int:
    config = load_config(Path(args.config))
    thresholds = flatten_thresholds(config)
    for override in args.fail_under or []:
        if "=" not in override:
            raise SystemExit(f"--fail-under expects metric=value, got {override!r}")
        name, raw_value = override.split("=", 1)
        thresholds[name] = float(raw_value)

    suites = _selected_suites(args.suite)
    models: list[str | None]
    if args.models:
        models = cast(list[str | None], _parse_csv(args.models))
    else:
        models = [args.model]

    cassette_dir = Path(args.cassette_dir) if args.cassette_dir else CASSETTE_DIR
    results_base = Path(args.results_dir) if args.results_dir else RESULTS_DIR
    runs: list[RunResult] = []
    for index, model in enumerate(models):
        destination = cassette_dir
        if args.mode == "record" and args.cassette_dir is None and len(models) > 1:
            destination = CASSETTE_DIR.parent / _sanitize(model or "default")
        run = await _run_single_model(
            model=model,
            args=args,
            config=config,
            thresholds=thresholds,
            suites=suites,
            cassette_dir=destination,
        )
        runs.append(run)
        print_summary(run)
        if args.report:
            write_reports(run, _results_directory(results_base, run, index))

    failed = [run for run in runs if not run.passed]
    return 1 if failed else 0


def _compare_command(args: argparse.Namespace) -> int:
    first = json.loads((Path(args.first) / "summary.json").read_text())
    second = json.loads((Path(args.second) / "summary.json").read_text())
    first_metrics = _flatten_payload(first)
    second_metrics = _flatten_payload(second)
    names = sorted(set(first_metrics) | set(second_metrics))
    print(f"{'metric':<40}{'first':>10}{'second':>10}{'delta':>10}")
    print("-" * 70)
    for name in names:
        left = first_metrics.get(name, 0.0)
        right = second_metrics.get(name, 0.0)
        print(f"{name:<40}{left:>10.3f}{right:>10.3f}{right - left:>+10.3f}")
    return 0


def _flatten_payload(payload: dict[str, Any]) -> dict[str, float]:
    aggregates = payload.get("aggregates", {})
    return {
        f"{suite}.{name}": float(value)
        for suite, metrics in aggregates.items()
        for name, value in metrics.items()
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m evals")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run = subparsers.add_parser("run", help="run evaluation suites")
    run.add_argument(
        "--suite", default="all", help="all or comma-separated suite names"
    )
    run.add_argument("--case", action="append", help="only run a case id (repeatable)")
    run.add_argument("--mode", choices=["replay", "live", "record"], default="replay")
    run.add_argument("--model", help="LLM model for live/record runs")
    run.add_argument("--models", help="comma-separated LLM models")
    run.add_argument("--embedding-model", help="embedding model for live runs")
    run.add_argument("--embedder", choices=["hash", "openai"], help="embedder backend")
    run.add_argument("--judge-model", help="LLM model for optional rubric judging")
    run.add_argument("--cassette-dir", help="directory containing replay cassettes")
    run.add_argument("--results-dir", help="directory for report artifacts")
    run.add_argument("--config", default=str(CONFIG_PATH))
    run.add_argument(
        "--fail-under",
        action="append",
        metavar="METRIC=VALUE",
        help="override a threshold, e.g. recall.recall_at_5=0.9",
    )
    run.add_argument("--no-report", action="store_false", dest="report", default=True)
    run.set_defaults(handler=_run_command_async)

    compare = subparsers.add_parser("compare", help="compare two result directories")
    compare.add_argument("first")
    compare.add_argument("second")
    compare.set_defaults(handler=_compare_command_async)
    return parser


async def _run_command_async(args: argparse.Namespace) -> int:
    return await _run_command(args)


async def _compare_command_async(args: argparse.Namespace) -> int:
    return _compare_command(args)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        raw_result = asyncio.run(args.handler(args))
        return int(raw_result)
    except MarmaError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

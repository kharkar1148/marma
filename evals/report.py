"""Human-readable and machine-readable evaluation reports."""

from pathlib import Path

from evals.loader import write_json
from evals.schema import RunResult

LOWER_IS_BETTER = {"forbidden_rate"}


def suite_metrics(run: RunResult) -> dict[str, dict[str, float]]:
    aggregates: dict[str, dict[str, float]] = {}
    for suite in run.suites:
        names: set[str] = set()
        for case in suite.cases:
            names.update(case.metrics)
        aggregates[suite.suite] = {
            name: suite.metric(name)
            for name in sorted(names)
        }
    return aggregates


def flat_metrics(run: RunResult) -> dict[str, float]:
    flat: dict[str, float] = {}
    for suite, metrics in suite_metrics(run).items():
        for name, value in metrics.items():
            flat[f"{suite}.{name}"] = value
    return flat


def apply_thresholds(run: RunResult) -> None:
    run.threshold_failures = []
    metrics = flat_metrics(run)
    for name, threshold in sorted(run.thresholds.items()):
        if name not in metrics:
            continue
        actual = metrics[name]
        lower_is_better = name.rsplit(".", 1)[-1] in LOWER_IS_BETTER
        failed = actual > threshold if lower_is_better else actual < threshold
        if failed:
            comparison = "<=" if lower_is_better else ">="
            run.threshold_failures.append(
                f"{name}={actual:.3f} (needs {comparison} {threshold:.3f})"
            )


def print_summary(run: RunResult) -> None:
    print()
    if run.model is not None:
        print(f"model: {run.model}  mode: {run.mode}  embedder: {run.embedding_model}")
    print(f"{'Suite':<18}{'Cases':>7}{'Passed':>8}  Metrics")
    print("-" * 78)
    for suite in run.suites:
        passed = sum(1 for case in suite.cases if case.passed)
        metrics = suite_metrics(run)[suite.suite]
        rendered = "  ".join(f"{name}={value:.2f}" for name, value in metrics.items())
        status = "" if passed == len(suite.cases) else "  FAIL"
        print(f"{suite.suite:<18}{len(suite.cases):>7}{passed:>8}  {rendered}{status}")
    print("-" * 78)
    failures = [
        (case.suite, case.case_id, failure)
        for suite in run.suites
        for case in suite.cases
        if case.failures
        for failure in case.failures
    ]
    if failures:
        print("\nFailures:")
        for suite_name, case_id, failure in failures:
            print(f"  [{suite_name}] {case_id}: {failure}")
    if run.threshold_failures:
        print("\nThreshold failures:")
        for failure in run.threshold_failures:
            print(f"  {failure}")
    print(f"\nResult: {'PASS' if run.passed else 'FAIL'}")


def write_reports(run: RunResult, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    aggregates = suite_metrics(run)
    payload = run.model_dump(mode="json")
    payload["aggregates"] = aggregates
    write_json(directory / "summary.json", payload)
    (directory / "report.md").write_text(_markdown(run, aggregates))


def _markdown(run: RunResult, aggregates: dict[str, dict[str, float]]) -> str:
    lines = ["# marma evaluation report", ""]
    lines.append(f"- Mode: `{run.mode}`")
    lines.append(f"- Model: `{run.model or 'n/a'}`")
    lines.append(f"- Embedding model: `{run.embedding_model or 'n/a'}`")
    lines.append(f"- Result: **{'PASS' if run.passed else 'FAIL'}**")
    lines.append("")
    lines.append("## Suites")
    lines.append("")
    lines.append("| Suite | Cases | Passed | Metrics |")
    lines.append("| --- | ---: | ---: | --- |")
    for suite in run.suites:
        passed = sum(1 for case in suite.cases if case.passed)
        metrics = ", ".join(
            f"{name}={value:.3f}" for name, value in aggregates[suite.suite].items()
        )
        lines.append(f"| {suite.suite} | {len(suite.cases)} | {passed} | {metrics} |")
    lines.append("")
    lines.append("## Failures")
    lines.append("")
    any_failure = False
    for suite in run.suites:
        for case in suite.cases:
            for failure in case.failures:
                any_failure = True
                lines.append(f"- `{suite.suite}/{case.case_id}`: {failure}")
    if not any_failure:
        lines.append("None.")
    if run.threshold_failures:
        lines.append("")
        lines.append("## Threshold failures")
        lines.append("")
        for failure in run.threshold_failures:
            lines.append(f"- {failure}")
    lines.append("")
    return "\n".join(lines)

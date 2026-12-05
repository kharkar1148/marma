"""Load evaluation datasets and configuration."""

import json
import tomllib
from pathlib import Path
from typing import Any

from evals.schema import BaseScenario
from marma.errors import MarmaError

EVALS_ROOT = Path(__file__).resolve().parent
DATASETS_DIR = EVALS_ROOT / "datasets"
CASSETTE_DIR = EVALS_ROOT / "recordings" / "default"
RESULTS_DIR = EVALS_ROOT / "results"
CONFIG_PATH = EVALS_ROOT / "config.toml"


def load_cases[CaseT: BaseScenario](path: Path, model: type[CaseT]) -> list[CaseT]:
    if not path.exists():
        raise MarmaError(f"Dataset does not exist: {path}")
    cases: list[CaseT] = []
    seen: set[str] = set()
    for line_number, raw in enumerate(path.read_text().splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        try:
            case = model.model_validate_json(line)
        except Exception as exc:
            raise MarmaError(f"{path}:{line_number}: invalid case: {exc}") from exc
        if case.id in seen:
            raise MarmaError(f"{path}:{line_number}: duplicate case id {case.id!r}")
        seen.add(case.id)
        cases.append(case)
    return cases


def load_config(path: Path = CONFIG_PATH) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("rb") as handle:
        return tomllib.load(handle)


def flatten_thresholds(config: dict[str, Any]) -> dict[str, float]:
    thresholds = config.get("thresholds", {})
    flat: dict[str, float] = {}
    for suite, values in thresholds.items():
        if isinstance(values, dict):
            for name, value in values.items():
                flat[f"{suite}.{name}"] = float(value)
        else:
            flat[str(suite)] = float(values)
    return flat


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")

"""Save a meaningful outcome, then recall it when a related task comes up.

Run from the repository root:

    poetry run python examples/learn_from_outcome.py
    poetry run python examples/learn_from_outcome.py --db data/my-marma.db

The script always saves its fixed sample outcome, including when ``--db`` is supplied; use a
disposable database rather than a production database.

Settings come from ``envs/.env`` (or ``.env`` at the repository root) when present, otherwise
from the process environment. The default database is temporary. Writes should represent
useful outcomes, not a copy of every conversation turn.
"""

import argparse
import asyncio
import sys
import tempfile
from pathlib import Path

from marma import MarmaSettings, Scope, create_engine
from marma.errors import MarmaError

ROOT = Path(__file__).resolve().parents[1]
ENV_FILE = next(
    (path for path in (ROOT / "envs" / ".env", ROOT / ".env") if path.exists()), None
)
SCOPE = Scope(tenant_id="demo", app_id="outcome-memory", namespace="example")
RESOLVED_OUTCOME = (
    "A release was delayed because the database migration ran after the application deploy. "
    "For releases with schema changes, run and verify the migration before deploying the app."
)
RELATED_TASK = "Preparing a release that includes a database schema change."


async def run_example(settings: MarmaSettings, db_path: Path) -> int:
    engine = create_engine(settings, db_path=db_path)
    try:
        result = await engine.remember(SCOPE, RESOLVED_OUTCOME)
        print(
            "Saved outcome: "
            f"added={len(result.added)} updated={len(result.updated)} "
            f"superseded={len(result.superseded)} unchanged={len(result.unchanged)}"
        )

        recommendation = await engine.advise(SCOPE, RELATED_TASK)
        if recommendation is None:
            print("No relevant memories found for the upcoming task.")
            return 0

        print(f"\nTask: {RELATED_TASK}")
        print(f"Advice: {recommendation.recommendation}")
        for index, step in enumerate(recommendation.steps, start=1):
            print(f"{index}. {step}")
        return 0
    finally:
        await engine.close()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Remember a resolved outcome and retrieve it for a related task."
    )
    parser.add_argument("--db", help="SQLite database path (default: temporary database)")
    args = parser.parse_args()
    settings = MarmaSettings(_env_file=ENV_FILE)

    def run(db_path: Path) -> int:
        try:
            return asyncio.run(run_example(settings, db_path))
        except MarmaError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2

    if args.db:
        return run(Path(args.db).expanduser())
    with tempfile.TemporaryDirectory(prefix="marma-outcome-example-") as temp_dir:
        return run(Path(temp_dir) / "memories.db")


if __name__ == "__main__":
    raise SystemExit(main())

"""Use an application event to retrieve timely advice from existing memories.

Run from the repository root:

    poetry run python examples/event_triggered_advice.py
    poetry run python examples/event_triggered_advice.py --db data/my-marma.db

Without ``--db``, the script uses a temporary database and seeds one sample memory. With
``--db``, it uses memories already stored in the configured scope. The host application
provides the event and decides how to present the recommendation; Marma does not watch event
sources or send notifications.
"""

import argparse
import asyncio
import sys
import tempfile
from pathlib import Path

from marma import EventPayload, MarmaSettings, Scope, create_engine, event_to_text
from marma.errors import MarmaError

ROOT = Path(__file__).resolve().parents[1]
ENV_FILE = next(
    (path for path in (ROOT / "envs" / ".env", ROOT / ".env") if path.exists()), None
)
SCOPE = Scope(tenant_id="demo", app_id="event-triggered-advice", namespace="example")


async def run_example(settings: MarmaSettings, db_path: Path, *, seed: bool) -> int:
    engine = create_engine(settings, db_path=db_path)
    try:
        if seed:
            await engine.store_memory(
                SCOPE,
                "Before an important customer conversation, review prior commitments and any "
                "open follow-ups.",
                tags=["work"],
            )

        event = EventPayload(
            scope=SCOPE,
            event_type="calendar_event",
            title="Upcoming customer conversation",
            description="Review the account and prepare for the discussion.",
        )
        situation = event_to_text(event)
        recommendation = await engine.advise(SCOPE, situation)

        print(f"Event context: {situation}")
        if recommendation is None:
            print("No relevant memories found.")
            return 0

        print(f"\nAdvice: {recommendation.recommendation}")
        for index, step in enumerate(recommendation.steps, start=1):
            print(f"{index}. {step}")
        print(f"\nBased on memory IDs: {', '.join(recommendation.memory_ids)}")
        return 0
    finally:
        await engine.close()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Retrieve advice when an application event makes it timely."
    )
    parser.add_argument("--db", help="SQLite database path (default: temporary demo database)")
    args = parser.parse_args()
    settings = MarmaSettings(_env_file=ENV_FILE)

    def run(db_path: Path, *, seed: bool) -> int:
        try:
            return asyncio.run(run_example(settings, db_path, seed=seed))
        except MarmaError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2

    if args.db:
        return run(Path(args.db).expanduser(), seed=False)
    with tempfile.TemporaryDirectory(prefix="marma-event-advice-example-") as temp_dir:
        return run(Path(temp_dir) / "memories.db", seed=True)


if __name__ == "__main__":
    raise SystemExit(main())

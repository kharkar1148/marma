from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np
from pydantic import BaseModel, Field

from marma.models import MemoryStatus, Scope, WisdomRecord
from marma.protocols import MemoryStore
from marma.vectors import cosine_similarities


@dataclass(frozen=True)
class MaintenanceConfig:
    decay_after_days: float = 60.0
    decay_factor: float = 0.9
    merge_threshold: float = 0.92
    retention_days: float = 30.0


class ConsolidationReport(BaseModel):
    expired: list[str] = Field(default_factory=list)
    merged: list[str] = Field(default_factory=list)
    decayed: list[str] = Field(default_factory=list)


async def consolidate(
    store: MemoryStore,
    *,
    now: datetime,
    config: MaintenanceConfig,
    scope: Scope | None = None,
) -> ConsolidationReport:
    report = ConsolidationReport()
    live: dict[str, tuple[WisdomRecord, list[float]]] = {}
    for record, embedding in await store.scan(scope, [MemoryStatus.ACTIVE]):
        if record.expires_at is not None and record.expires_at <= now:
            expired = record.model_copy(update={"status": MemoryStatus.EXPIRED, "updated_at": now})
            await store.update(expired)
            report.expired.append(record.id)
        else:
            live[record.id] = (record, embedding)

    active = await _merge_duplicates(store, live, now=now, config=config, report=report)
    await _decay_unreinforced(store, active, now=now, config=config, report=report)
    return report


async def prune(
    store: MemoryStore,
    *,
    now: datetime,
    config: MaintenanceConfig,
    scope: Scope | None = None,
) -> int:
    cutoff = now - timedelta(days=config.retention_days)
    rows = await store.scan(scope, [MemoryStatus.EXPIRED, MemoryStatus.SUPERSEDED])
    doomed = [record.id for record, _ in rows if record.updated_at <= cutoff]
    await store.delete(doomed)
    return len(doomed)


async def _merge_duplicates(
    store: MemoryStore,
    live: dict[str, tuple[WisdomRecord, list[float]]],
    *,
    now: datetime,
    config: MaintenanceConfig,
    report: ConsolidationReport,
) -> dict[str, WisdomRecord]:
    current = {record_id: record for record_id, (record, _) in live.items()}
    ordered = sorted(
        live.values(),
        key=lambda pair: (-pair[0].reinforcement_count, -pair[0].salience, pair[0].created_at),
    )
    absorbed: set[str] = set()

    for index, (survivor, survivor_vector) in enumerate(ordered):
        if survivor.id in absorbed:
            continue
        peers = [
            (record, vector)
            for record, vector in ordered[index + 1 :]
            if record.id not in absorbed and record.horizon == survivor.horizon
        ]
        if not peers:
            continue
        matrix = np.asarray([vector for _, vector in peers], dtype=np.float32)
        similarities = cosine_similarities(matrix, np.asarray(survivor_vector, dtype=np.float32))
        duplicates = [
            record
            for (record, _), score in zip(peers, similarities, strict=True)
            if score >= config.merge_threshold
        ]
        if not duplicates:
            continue

        merged = current[survivor.id]
        for duplicate in duplicates:
            merged = merged.model_copy(
                update={
                    "reinforcement_count": merged.reinforcement_count
                    + 1
                    + duplicate.reinforcement_count,
                    "salience": max(merged.salience, duplicate.salience),
                    "expires_at": _latest_expiry(merged.expires_at, duplicate.expires_at),
                    "last_reinforced_at": now,
                    "updated_at": now,
                }
            )
            retired = duplicate.model_copy(
                update={
                    "status": MemoryStatus.SUPERSEDED,
                    "superseded_by": survivor.id,
                    "updated_at": now,
                }
            )
            await store.update(retired)
            absorbed.add(duplicate.id)
            report.merged.append(duplicate.id)

        await store.update(merged)
        current[survivor.id] = merged

    return {record_id: record for record_id, record in current.items() if record_id not in absorbed}


async def _decay_unreinforced(
    store: MemoryStore,
    active: dict[str, WisdomRecord],
    *,
    now: datetime,
    config: MaintenanceConfig,
    report: ConsolidationReport,
) -> None:
    cutoff = now - timedelta(days=config.decay_after_days)
    for record in active.values():
        if record.reinforcement_count > 0:
            continue
        anchor = record.last_reinforced_at or record.created_at
        if anchor > cutoff:
            continue
        decayed = record.model_copy(
            update={"salience": record.salience * config.decay_factor, "updated_at": now}
        )
        await store.update(decayed)
        report.decayed.append(record.id)


def _latest_expiry(first: datetime | None, second: datetime | None) -> datetime | None:
    if first is None or second is None:
        return None
    return max(first, second)

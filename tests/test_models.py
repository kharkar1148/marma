from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from marma.models import Horizon, MemoryStatus, Scope, WisdomCandidate, WisdomRecord


def test_candidate_defaults_to_long_term() -> None:
    candidate = WisdomCandidate(trigger_condition="when X", lesson="do Y", salience=0.5)
    assert candidate.horizon == Horizon.LONG_TERM
    assert candidate.ttl_seconds is None


def test_salience_must_be_in_unit_interval() -> None:
    with pytest.raises(ValidationError):
        WisdomCandidate(trigger_condition="a", lesson="b", salience=1.5)


def test_ttl_must_be_positive() -> None:
    with pytest.raises(ValidationError):
        WisdomCandidate(trigger_condition="a", lesson="b", salience=0.5, ttl_seconds=0)


def test_record_defaults() -> None:
    now = datetime.now(UTC)
    record = WisdomRecord(
        scope=Scope(tenant_id="t1"),
        trigger_condition="when X",
        lesson="do Y",
        salience=0.7,
        created_at=now,
        updated_at=now,
    )
    assert record.status == MemoryStatus.ACTIVE
    assert record.reinforcement_count == 0
    assert record.expires_at is None
    assert len(record.id) == 32


def test_scope_defaults() -> None:
    scope = Scope(tenant_id="t1")
    assert scope.namespace == "default"
    assert scope.user_id is None
    assert scope.app_id is None

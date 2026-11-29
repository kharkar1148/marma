from dataclasses import dataclass

from marma.models import EventPayload, WisdomCandidate

DEFAULT_IGNORED_EVENT_TYPES: frozenset[str] = frozenset({"heartbeat", "ping", "poll", "page_view"})


def event_to_text(event: EventPayload) -> str:
    head = f"{event.event_type}: {event.title}" if event.title else event.event_type
    details: list[str] = []
    if event.description:
        details.append(event.description)
    if event.location:
        details.append(f"location={event.location}")
    if event.attendees:
        details.append(f"attendees={', '.join(event.attendees)}")
    details.extend(f"{key}={value}" for key, value in event.data.items() if value is not None)
    return "; ".join([head, *details])


@dataclass(frozen=True)
class SalienceGate:
    ignored_event_types: frozenset[str] = DEFAULT_IGNORED_EVENT_TYPES
    min_text_length: int = 20
    min_candidate_salience: float = 0.3

    def allows_event(self, event: EventPayload) -> bool:
        if event.event_type.lower() in self.ignored_event_types:
            return False
        has_content = bool(event.title or event.description or event.data)
        return has_content or len(event_to_text(event)) >= self.min_text_length

    def allows_text(self, text: str) -> bool:
        return len(text.strip()) >= self.min_text_length

    def allows_candidate(self, candidate: WisdomCandidate) -> bool:
        return candidate.salience >= self.min_candidate_salience

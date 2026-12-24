import re
from collections.abc import Sequence
from typing import Literal
from xml.sax.saxutils import escape, quoteattr

from marma.models import MemoryEvidence, RecallHit


def format_trigger(trigger: str) -> str:
    """Render a memory trigger with a single leading When."""
    condition = re.sub(r"^(?:when(?:\s+|$))+", "", trigger.strip(), flags=re.IGNORECASE)
    return f"When {condition}" if condition else "When"


def format_recall(
    hits: Sequence[RecallHit],
    *,
    style: Literal["xml", "markdown"] = "xml",
) -> str:
    if not hits:
        return ""
    if style == "markdown":
        return _markdown(hits)
    return _xml(hits)


def _document_evidence(evidence: Sequence[MemoryEvidence]) -> list[MemoryEvidence]:
    return [item for item in evidence if item.origin_kind == "document" and item.active]


def _xml(hits: Sequence[RecallHit]) -> str:
    lines = ["<memories>"]
    for hit in hits:
        record = hit.record
        lines.append(
            f'  <memory id="{escape(record.id)}" salience="{record.salience:.2f}" '
            f'horizon="{record.horizon.value}">'
        )
        lines.append(f"    <trigger>{escape(record.trigger_condition)}</trigger>")
        lines.append(f"    <lesson>{escape(record.lesson)}</lesson>")
        for evidence in _document_evidence(hit.evidence):
            attributes = [
                f"document={quoteattr(evidence.document_title or evidence.document_id or '')}"
            ]
            if evidence.section:
                attributes.append(f"section={quoteattr(evidence.section)}")
            attributes.append(f"document_id={quoteattr(evidence.document_id or '')}")
            if evidence.chunk_id:
                attributes.append(f"chunk_id={quoteattr(evidence.chunk_id)}")
            quote = evidence.quote or ""
            lines.append(f"    <source {' '.join(attributes)}>{escape(quote)}</source>")
        lines.append("  </memory>")
    lines.append("</memories>")
    return "\n".join(lines)


def _markdown(hits: Sequence[RecallHit]) -> str:
    lines = ["## Relevant lessons"]
    for hit in hits:
        record = hit.record
        line = f"- {format_trigger(record.trigger_condition)}: {record.lesson}"
        citations: list[str] = []
        for evidence in _document_evidence(hit.evidence):
            title = evidence.document_title or evidence.document_id or "source"
            location = f" §{evidence.section}" if evidence.section else ""
            citations.append(f"{title}{location}")
        if citations:
            line += f" — *{'; '.join(citations)}*"
        lines.append(line)
    return "\n".join(lines)

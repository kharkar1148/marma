from collections.abc import Sequence
from typing import Literal
from xml.sax.saxutils import escape

from marma.models import RecallHit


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
        lines.append("  </memory>")
    lines.append("</memories>")
    return "\n".join(lines)


def _markdown(hits: Sequence[RecallHit]) -> str:
    lines = ["## Relevant lessons"]
    for hit in hits:
        record = hit.record
        lines.append(f"- When {record.trigger_condition}: {record.lesson}")
    return "\n".join(lines)

# What to use Marma for

Marma is a memory component for applications and AI agents, not an assistant that monitors
your activity on its own. Your application chooses what information to send, which scope it
belongs to, and when to recall memories or ask for advice.

It is a good fit when you want to turn selected experiences into reusable lessons, reconcile
new lessons with existing ones, and retrieve relevant guidance later.

## Try the examples

Install the project dependencies and configure an LLM and embedding provider as described in
the [README](../README.md#install) and [adoption guide](adopting-marma.md#3-configure). Then
run from the repository root:

```bash
poetry run python examples/event_triggered_advice.py
poetry run python examples/learn_from_outcome.py
```

Each script uses a temporary SQLite database by default. Pass `--db <path>` to use a
persistent database. The event example seeds a sample lesson only in its temporary demo
database; with `--db`, it looks for relevant memories already present in that scope.
The outcome example always writes its fixed sample release lesson to the selected database,
including when `--db` is used. Use a disposable database for that example, not a production
database.

## Suggested use cases

### Event-triggered advice

An application can use an event as a cue to look up relevant memories. For example, a
calendar, workflow, or operations app can pass the event context to `engine.advise()` and
choose whether to show the recommendation in a notification, prompt, or task view.

Marma does not watch calendars, subscribe to event sources, or send notifications. The host
application owns those integrations and decides when to call Marma. See
[`examples/event_triggered_advice.py`](../examples/event_triggered_advice.py).

### Learn from completed work

After a meaningful outcome is known, an application can pass a short summary to
`engine.remember()`. Later, before a similar task, it can call `recall()` or `advise()` to
bring back relevant lessons. This can suit resolved support cases, deployment outcomes, and
completed workflows. Avoid sending every message or routine event; save outcomes that could
change how someone handles a future situation.

See [`examples/learn_from_outcome.py`](../examples/learn_from_outcome.py).

### Keep useful preferences and practices

An assistant can store durable preferences or project practices in a scope and recall them
when they matter. Use separate scopes for different users, projects, or applications, and
only save information that is useful beyond the current conversation.

### Retrieve procedures from source documents

Use document ingestion for text-based policies, runbooks, or procedures that should be
retrievable with source evidence. Marma extracts actionable procedures and keeps citations
to the source text. Document ingestion supports Markdown, plain text, and PDFs with embedded
text. Marma does not perform OCR. See the
[document example](../examples/document_procedures.py).


## Practical guidance

1. Write memories after an outcome is known, not after every message.
2. Use a consistent scope so reads and writes address the same memory set.
3. Call `recall()` or `advise()` with the current situation, then let the host decide how to
   use the result. A retrieved lesson is guidance, not a replacement for policy or judgment.
4. Start in shadow mode and review what Marma would recall before injecting it into an agent
   prompt or displaying it to a user.

For setup, provider configuration, data handling, and deployment notes, see the
[adoption guide](adopting-marma.md).

## When Marma may not be the right tool

- **A complete conversation archive:** Marma extracts lessons; it is not designed to preserve
  every chat turn for transcript search.
- **A source of truth for changing records:** Keep authoritative policies, account data, and
  live operational state in their source systems. Marma can surface related lessons, but
  verify important or time-sensitive information against the source.
- **Codebase understanding:** Marma does not parse source code or build symbol and call graphs.
- **An autonomous calendar or notification product:** Marma provides event, recall, and
  advice APIs. Scheduling, integrations, user consent, and delivery remain the application's
  responsibility.
- **A no-review path for sensitive data:** Submitted text and queries go to the configured
  LLM and embedding providers. Review their data handling before sending sensitive content;
  the local SQLite database is not encrypted by Marma.

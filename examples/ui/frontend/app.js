const SCOPE_KEY = "marma.console.scope";
const TAB_KEY = "marma.console.tab";
const THEME_KEY = "marma.console.theme";

const DEFAULT_SCOPE = {
  tenant_id: "demo",
  user_id: "",
  app_id: "support-bot",
  namespace: "default",
};

const SAMPLES = [
  "Flights booked through the corporate portal are reimbursed only if they're economy class and booked at least 14 days ahead.",
  "My sister's birthday is on March 9, and she likes peonies more than roses.",
  "When I travel to Lisbon, the 28 tram is the fastest way to reach Alfama, but it gets packed after 10am.",
];

const SAMPLE_DOCUMENT = `# Refund Policy
## Approval
Refunds over $500 require manager approval before they are issued.
## Timing
Refunds are processed within 5 business days after approval.
`;

const $ = (selector, root = document) => root.querySelector(selector);
const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];

function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (value === undefined || value === null) continue;
    if (key === "class") node.className = value;
    else if (key === "text") node.textContent = String(value);
    else node.setAttribute(key, value);
  }
  for (const child of children) {
    if (child !== null && child !== undefined) node.append(child);
  }
  return node;
}

function formData(form) {
  return Object.fromEntries(new FormData(form).entries());
}

function parseTags(raw) {
  if (Array.isArray(raw)) return raw.filter(Boolean);
  if (typeof raw === "string" && raw.trim()) {
    try {
      const parsed = JSON.parse(raw);
      return Array.isArray(parsed) ? parsed.filter(Boolean) : [];
    } catch (_) {
      return [];
    }
  }
  return [];
}

/* ------------------------------------------------------------------ theme */

function currentTheme() {
  return document.documentElement.dataset.theme === "dark" ? "dark" : "light";
}

function syncThemeButton() {
  const button = $("#theme-toggle");
  if (!button) return;
  const dark = currentTheme() === "dark";
  button.textContent = dark ? "☀" : "☾";
  button.title = dark ? "Switch to light theme" : "Switch to dark theme";
  button.setAttribute("aria-label", button.title);
}

function setupTheme() {
  syncThemeButton();
  $("#theme-toggle")?.addEventListener("click", () => {
    const next = currentTheme() === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    try {
      localStorage.setItem(THEME_KEY, next);
    } catch (_) {
      /* ignore storage failures */
    }
    syncThemeButton();
  });
}

/* ------------------------------------------------------------------ scope */

function readSavedScope() {
  try {
    const saved = JSON.parse(localStorage.getItem(SCOPE_KEY) || "{}");
    return saved && typeof saved === "object" ? saved : {};
  } catch (_) {
    return {};
  }
}

function getScope() {
  return {
    tenant_id: $("#scope-tenant").value.trim() || "demo",
    user_id: $("#scope-user").value.trim() || null,
    app_id: $("#scope-app").value.trim() || null,
    namespace: $("#scope-namespace").value.trim() || "default",
  };
}

function saveScope() {
  try {
    localStorage.setItem(SCOPE_KEY, JSON.stringify(getScope()));
  } catch (_) {
    /* ignore storage failures */
  }
  updateScopeSummary();
}

let scopeRefreshTimer = null;

function scheduleScopeRefresh() {
  if (scopeRefreshTimer) window.clearTimeout(scopeRefreshTimer);
  scopeRefreshTimer = window.setTimeout(async () => {
    scopeRefreshTimer = null;
    for (const selector of [
      "#remember-result",
      "#document-result",
      "#document-qa-result",
      "#recall-result",
      "#advise-result",
      "#event-result",
      "#maintenance-result",
    ]) {
      $(selector)?.replaceChildren();
    }
    await Promise.allSettled([
      refreshDocuments(),
      refreshMemories(),
    ]);
  }, 500);
}

function updateScopeSummary() {
  const scope = getScope();
  const parts = [scope.tenant_id, scope.user_id, scope.app_id, scope.namespace].filter(Boolean);
  const summary = $("#scope-summary");
  if (summary) summary.textContent = parts.join(" / ");
}

function fillScope(scope) {
  $("#scope-tenant").value = scope.tenant_id ?? DEFAULT_SCOPE.tenant_id;
  $("#scope-user").value = scope.user_id ?? DEFAULT_SCOPE.user_id;
  $("#scope-app").value = scope.app_id ?? DEFAULT_SCOPE.app_id;
  $("#scope-namespace").value = scope.namespace ?? DEFAULT_SCOPE.namespace;
  updateScopeSummary();
}

function loadScope() {
  const saved = readSavedScope();
  fillScope({ ...DEFAULT_SCOPE, ...saved });
  for (const input of $$(".scope-card input")) {
    input.addEventListener("input", () => {
      saveScope();
      scheduleScopeRefresh();
    });
  }
  $("#reset-scope")?.addEventListener("click", () => {
    fillScope(DEFAULT_SCOPE);
    saveScope();
    scheduleScopeRefresh();
    showToast("Scope reset to defaults.", "success");
  });
}

/* -------------------------------------------------------------------- api */

let apiConfigPromise = null;

function getApiConfig() {
  if (!apiConfigPromise) {
    apiConfigPromise = fetch("/api/config")
      .then(async (response) => {
        const data = await response.json().catch(() => ({}));
        if (!response.ok) throw new Error(data.error || response.statusText);
        if (!data.csrf_token) throw new Error("CSRF token is unavailable.");
        return data;
      })
      .catch((error) => {
        apiConfigPromise = null;
        throw error;
      });
  }
  return apiConfigPromise;
}

async function api(path, body) {
  const headers = {};
  if (body !== undefined) {
    headers["Content-Type"] = "application/json";
    headers["X-CSRF-Token"] = (await getApiConfig()).csrf_token;
  }
  const options =
    body === undefined
      ? {}
      : {
          method: "POST",
          headers,
          body: JSON.stringify(body),
        };
  const response = await fetch(path, options);
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.error || response.statusText);
  return data;
}

async function apiForm(path, formData) {
  const csrfToken = (await getApiConfig()).csrf_token;
  const response = await fetch(path, {
    method: "POST",
    headers: { "X-CSRF-Token": csrfToken },
    body: formData,
  });
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.error || response.statusText);
  return data;
}

function scopeQuery(scope = getScope()) {
  const params = new URLSearchParams();
  for (const [key, value] of Object.entries(scope)) {
    if (value !== null && value !== undefined && value !== "") params.set(key, value);
  }
  return params.toString();
}

/* ------------------------------------------------------------ ui helpers */

let toastTimer;

function showToast(message, type = "error") {
  const toast = $("#toast");
  toast.textContent = message;
  toast.className = `toast ${type}`;
  toast.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => {
    toast.hidden = true;
  }, type === "success" ? 3500 : 6000);
}

function showError(message) {
  showToast(message, "error");
}

function setBusy(root, busy) {
  if (!root) return;
  root.classList.toggle("is-busy", busy);
  for (const button of $$("button", root)) button.disabled = busy;
}

async function withBusy(root, action) {
  setBusy(root, true);
  try {
    await action();
  } catch (error) {
    clearLoading();
    showError(error.message);
  } finally {
    setBusy(root, false);
  }
}

function loadingCard(label) {
  return el(
    "div",
    { class: "card loading", role: "status" },
    el("span", { class: "spinner", "aria-hidden": "true" }),
    el("span", { class: "muted", text: label }),
  );
}

function showLoading(container, label) {
  container?.replaceChildren(loadingCard(label));
}

function clearLoading() {
  for (const node of $$(".results")) {
    if ($(".card.loading", node)) node.replaceChildren();
  }
}

function copyText(text) {
  if (navigator.clipboard?.writeText) {
    return navigator.clipboard.writeText(text).then(
      () => showToast("Copied to clipboard.", "success"),
      () => fallbackCopy(text),
    );
  }
  return Promise.resolve(fallbackCopy(text));
}

function fallbackCopy(text) {
  const area = el("textarea", { class: "visually-hidden" });
  area.value = text;
  document.body.append(area);
  area.select();
  try {
    document.execCommand("copy");
    showToast("Copied to clipboard.", "success");
  } catch (_) {
    showError("Could not copy to the clipboard.");
  } finally {
    area.remove();
  }
}

function copyButton() {
  return el(
    "button",
    { type: "button", class: "ghost small-button", "aria-label": "Copy to clipboard" },
    "Copy",
  );
}

function attachCopy(button, text) {
  button.addEventListener("click", () => copyText(text));
  return button;
}

/* ------------------------------------------------------------- rendering */

function statusBadge(status) {
  const value = status || "unknown";
  return el("span", {
    class: `badge ${value}`,
    text: value.replaceAll("_", " "),
  });
}

function humanize(value) {
  return String(value ?? "").replaceAll("_", " ");
}

function formatDate(value) {
  if (!value) return "—";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return String(value).slice(0, 16).replace("T", " ");
  return date.toLocaleString(undefined, {
    month: "short",
    day: "numeric",
    year: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

function tagList(raw, className = "tag-list") {
  const tags = parseTags(raw);
  if (!tags.length) return null;
  return el("div", { class: className }, ...tags.map((tag) => el("span", { class: "tag-chip", text: tag })));
}

function scoreBar(score) {
  const value = Number(score) || 0;
  const width = Math.max(0, Math.min(1, value)) * 100;
  const bar = el("span", {});
  bar.style.width = `${width}%`;
  return el(
    "div",
    { class: "score", title: `Similarity score ${value.toFixed(3)}` },
    el("span", { text: value.toFixed(3) }),
    el("div", { class: "bar" }, bar),
  );
}

function documentCitations(evidence) {
  if (!Array.isArray(evidence)) return null;
  const active = evidence.filter(
    (item) => item && item.origin_kind === "document" && item.active !== false,
  );
  if (!active.length) return null;
  return el(
    "div",
    { class: "citations" },
    ...active.map((item) => {
      const label = [
        item.document_title || item.document_id || "source",
        item.section ? `§${item.section}` : null,
      ]
        .filter(Boolean)
        .join(" · ");
      return el(
        "blockquote",
        { class: "citation" },
        item.quote ? el("p", { class: "quote", text: item.quote }) : null,
        el("cite", { text: label }),
      );
    }),
  );
}

function triggerWithoutWhen(trigger) {
  return trigger.trim().replace(/^(?:when(?:\s+|$))+/i, "");
}

function formatTrigger(trigger) {
  const condition = triggerWithoutWhen(trigger);
  return condition ? `When ${condition}` : "When";
}

function memoryCard(record, { source, score, cited = false, evidence } = {}) {
  const meta = el(
    "div",
    { class: "meta" },
    statusBadge(record.status),
    el("span", { class: "badge", text: humanize(record.horizon) }),
    el("span", { class: "badge", text: `salience ${Number(record.salience).toFixed(2)}` }),
    el("span", { class: "badge", text: `reinforced ${record.reinforcement_count}×` }),
    source ? el("span", { class: "badge source", text: source }) : null,
    cited ? el("span", { class: "badge cited", text: "cited" }) : null,
    score !== undefined ? scoreBar(score) : null,
  );
  return el(
    "article",
    { class: cited ? "memory cited" : "memory" },
    el("div", { class: "trigger", text: formatTrigger(record.trigger_condition) }),
    el("div", { class: "lesson", text: record.lesson }),
    documentCitations(evidence),
    tagList(record.tags),
    meta,
  );
}

function renderPromptBlock(block) {
  return el(
    "div",
    { class: "card" },
    el(
      "div",
      { class: "card-head" },
      el(
        "div",
        {},
        el("h2", { text: "Prompt block" }),
        el("p", { class: "muted small", text: "Paste this into a system prompt." }),
      ),
      attachCopy(copyButton(), block),
    ),
    el("pre", { text: block || "(empty)" }),
  );
}

function renderHits(hits, block) {
  const container = $("#recall-result");
  container.replaceChildren();
  if (!hits.length) {
    container.append(
      el(
        "div",
        { class: "card empty-state" },
        el("div", { class: "empty-icon", text: "◇" }),
        el("h2", { text: "No matching memories" }),
        el("p", { class: "muted small", text: "Try a broader query or add a memory first." }),
      ),
    );
    return;
  }
  const card = el(
    "div",
    { class: "card" },
    el("h2", { text: `${hits.length} matching lesson${hits.length === 1 ? "" : "s"}` }),
  );
  for (const hit of hits) {
    card.append(
      memoryCard(hit.record, { source: hit.source, score: hit.score, evidence: hit.evidence }),
    );
  }
  container.append(card, renderPromptBlock(block || formatBlock(hits)));
}

function formatBlock(hits) {
  const lines = hits.map(
    (hit) => `- ${formatTrigger(hit.record.trigger_condition)}, ${hit.record.lesson}`,
  );
  return lines.join("\n");
}

function renderAdvice(
  data,
  container = $("#advise-result"),
  {
    sourcesTitle = "Memories consulted",
    emptyTitle = "Nothing to recommend yet",
    emptyText = "No relevant memories were found. Add a few lessons and try again.",
  } = {},
) {
  container.replaceChildren();

  if (!data.recommendation) {
    container.append(
      el(
        "div",
        { class: "card empty-state" },
        el("div", { class: "empty-icon", text: "◇" }),
        el("h2", { text: emptyTitle }),
        el("p", {
          class: "muted small",
          text: emptyText,
        }),
      ),
    );
    return;
  }

  const { recommendation, sources } = data;
  const cited = new Set(recommendation.memory_ids || []);

  const steps = recommendation.steps.length
    ? el(
        "ol",
        { class: "steps" },
        ...recommendation.steps.map((step) => el("li", { text: step })),
      )
    : el("div", { class: "muted small", text: "No concrete steps were suggested." });

  container.append(
    el(
      "div",
      { class: "card recommendation" },
      el("div", { class: "card-head" }, el("h2", { text: "Recommendation" })),
      el("p", { class: "lead", text: recommendation.recommendation }),
      steps,
    ),
  );

  const sourceCard = el(
    "div",
    { class: "card" },
    el(
      "div",
      { class: "card-head" },
      el(
        "div",
        {},
        el("h2", { text: `${sourcesTitle} (${sources.length})` }),
        el("p", {
          class: "muted small",
          text: "Highlighted lessons were cited in the recommendation.",
        }),
      ),
    ),
  );
  for (const hit of sources) {
    sourceCard.append(
      memoryCard(hit.record, {
        source: hit.source,
        score: hit.score,
        cited: cited.has(hit.record.id),
        evidence: hit.evidence,
      }),
    );
  }
  container.append(sourceCard);
}

function statGrid(entries) {
  return el(
    "div",
    { class: "stat-grid" },
    ...entries.map(([label, value]) =>
      el(
        "div",
        { class: `stat ${value ? "has-value" : ""}` },
        el("span", { class: "stat-value", text: String(value) }),
        el("span", { class: "stat-label", text: label }),
      ),
    ),
  );
}

function renderIngestResult(data, title = "Saved to memory") {
  const container = $("#remember-result");
  container.replaceChildren();

  if (data.skipped_reason) {
    container.append(
      el(
        "div",
        { class: "card empty-state" },
        el("div", { class: "empty-icon", text: "○" }),
        el("h2", { text: "Nothing was stored" }),
        el("p", {
          class: "muted small",
          text: `The text was skipped because of the ${data.skipped_reason} policy.`,
        }),
      ),
    );
    return;
  }

  const added = data.added?.length ?? 0;
  const superseded = data.superseded?.length ?? 0;
  const unchanged = data.unchanged?.length ?? 0;
  const total = added + superseded + unchanged;

  container.append(
    el(
      "div",
      { class: "card" },
      el(
        "div",
        { class: "card-head" },
        el(
          "div",
          {},
          el("h2", { text: title }),
          el("p", {
            class: "muted small",
            text: total ? "The memory engine processed this text." : "No changes were applied.",
          }),
        ),
      ),
      statGrid([
        ["added", added],
        ["superseded", superseded],
        ["unchanged", unchanged],
      ]),
    ),
  );
}

function renderDocumentIngestResult(data) {
  const container = $("#document-result");
  container.replaceChildren();

  const created = data.created?.length ?? 0;
  const superseded = data.superseded?.length ?? 0;
  const unchanged = data.unchanged?.length ?? 0;
  const status = humanize(data.status || "");
  let heading = "Document source stored";
  let note = "This independent source was compiled into cited procedures.";
  if (data.status === "empty") {
    heading = "Document stored";
    note = "No actionable procedures were extracted from this source.";
  } else if (data.status === "scheduled") {
    heading = "Document scheduled";
    note = "Processing runs in the background. The document list updates as it progresses.";
  }

  container.append(
    el(
      "div",
      { class: "card" },
      el(
        "div",
        { class: "card-head" },
        el(
          "div",
          {},
          el("h2", { text: heading }),
          el("p", {
            class: "muted small",
            text: `${data.document_key} · ${status} — ${note}`,
          }),
        ),
      ),
      statGrid([
        ["created", created],
        ["superseded", superseded],
        ["unchanged", unchanged],
      ]),
    ),
  );
}

function renderMaintenanceResult(kind, data) {
  const container = $("#maintenance-result");
  container.replaceChildren();

  if (kind === "prune") {
    const deleted = Number(data.deleted) || 0;
    container.append(
      el(
        "div",
        { class: "card" },
        el("h2", { text: "Prune complete" }),
        el("p", {
          class: "muted small",
          text: deleted
            ? `${deleted} old record${deleted === 1 ? "" : "s"} deleted.`
            : "Nothing needed pruning.",
        }),
      ),
    );
    return;
  }

  const expired = data.expired?.length ?? 0;
  const merged = data.merged?.length ?? 0;
  const decayed = data.decayed?.length ?? 0;
  container.append(
    el(
      "div",
      { class: "card" },
      el(
        "div",
        { class: "card-head" },
        el(
          "div",
          {},
          el("h2", { text: "Consolidation complete" }),
          el("p", {
            class: "muted small",
            text: "Expired, merged, and decayed memories in the current scope.",
          }),
        ),
      ),
      statGrid([
        ["expired", expired],
        ["merged", merged],
        ["decayed", decayed],
      ]),
    ),
  );
}

/* ------------------------------------------------------------- documents */

function formatDocumentStats(stats) {
  const tokens = Number(stats.total_tokens) || 0;
  const estimated = stats.token_usage_estimated ? "estimated " : "";
  return (
    `${stats.chunks_processed}/${stats.chunks_total} chunks · ` +
    `${stats.procedures_extracted} procedures · ` +
    `${stats.llm_calls} LLM calls · ` +
    `${estimated}${tokens.toLocaleString()} tokens · ` +
    `${Number(stats.embedding_tokens || 0).toLocaleString()} embedding tokens · ` +
    `${Number(stats.duration_seconds).toFixed(2)}s`
  );
}

function renderDocumentDetail(payload) {
  const { document, chunks = [], memories = [] } = payload;
  const wrap = el("div", { class: "doc-detail-body" });
  const chunkNoun = chunks.length === 1 ? "chunk" : "chunks";
  const ruleNoun = memories.length === 1 ? "rule record" : "rule records";
  wrap.append(
    el(
      "div",
      { class: "meta" },
      el("span", { class: "badge", text: humanize(document.kind) }),
      el("span", { class: "badge", text: `${chunks.length} ${chunkNoun}` }),
      el("span", { class: "badge", text: `${memories.length} ${ruleNoun}` }),
      document.source_uri ? el("span", { class: "badge source", text: document.source_uri }) : null,
    ),
  );

  if (document.status && document.status !== "ready") {
    wrap.append(
      el("p", {
        class: "muted small",
        text:
          document.status === "failed"
            ? `Processing failed${document.error ? `: ${document.error}` : "."}`
            : `Processing status: ${document.status === "pending" ? "queued" : document.status}.`,
      }),
    );
  }
  if (document.stats) {
    wrap.append(
      el("p", {
        class: "muted small",
        text: `Processing summary: ${formatDocumentStats(document.stats)}.`,
      }),
    );
  }

  if (!memories.length) {
    wrap.append(el("p", { class: "muted small", text: "No procedures extracted from this document." }));
  } else {
    wrap.append(el("h3", { class: "doc-section-title", text: "Rules" }));
    for (const record of memories) wrap.append(memoryCard(record));
  }

  if (chunks.length) {
    const source = el(
      "details",
      { class: "doc-source" },
      el("summary", { text: `Source text (${chunks.length} ${chunkNoun})` }),
      ...chunks.map((chunk) =>
        el(
          "div",
          { class: "doc-chunk" },
          chunk.section ? el("div", { class: "chunk-section", text: chunk.section }) : null,
          el("pre", { text: chunk.text }),
        ),
      ),
    );
    wrap.append(source);
  }
  return wrap;
}

function documentItem(doc) {
  const head = el(
    "div",
    { class: "doc-head" },
    el(
      "div",
      { class: "doc-heading" },
      el(
        "div",
        { class: "doc-title" },
        el("strong", { text: doc.title }),
        doc.status && doc.status !== "ready"
          ? el("span", {
              class: "badge",
              text: doc.status === "pending" ? "queued" : doc.status,
            })
          : null,
        el("span", {
          class: "badge",
          text: `${doc.rule_count} active ${doc.rule_count === 1 ? "rule" : "rules"}`,
        }),
      ),
      el("p", {
        class: "muted small",
        text: `${doc.document_key} · ${humanize(doc.kind)} · ingested ${formatDate(doc.ingested_at)}`,
      }),
      doc.stats
        ? el("p", { class: "muted small", text: formatDocumentStats(doc.stats) })
        : null,
      doc.status === "failed" && doc.error
        ? el("p", { class: "muted small", text: `Processing failed: ${doc.error}` })
        : null,
    ),
    el("div", { class: "button-group" }),
  );
  const actions = $(".button-group", head);
  const detail = el("div", { class: "doc-detail", hidden: "" });
  const viewButton = el("button", {
    type: "button",
    class: "ghost small-button",
    text: "View rules",
  });
  viewButton.addEventListener("click", async () => {
    if (!detail.hidden) {
      detail.hidden = true;
      viewButton.textContent = "View rules";
      return;
    }
    detail.hidden = false;
    viewButton.textContent = "Hide rules";
    if (detail.dataset.loaded) return;
    viewButton.disabled = true;
    detail.replaceChildren(loadingCard("Loading document…"));
    try {
      const payload = await api(
        `/api/documents/${encodeURIComponent(doc.document_id)}?${scopeQuery()}`,
      );
      detail.replaceChildren(renderDocumentDetail(payload));
      detail.dataset.loaded = "true";
    } catch (error) {
      detail.replaceChildren(el("p", { class: "muted small", text: error.message }));
      showError(error.message);
    } finally {
      viewButton.disabled = false;
    }
  });

  const removeButton = el("button", {
    type: "button",
    class: "ghost small-button danger",
    text: "Remove",
  });
  removeButton.addEventListener("click", () => {
    const confirmed = window.confirm(
      `Remove “${doc.title}”?\n\nDocument-only rules and citations from this document will be deleted.`,
    );
    if (!confirmed) return;
    withBusy($("#documents-list"), async () => {
      const result = await api("/api/documents/delete", {
        scope: getScope(),
        document_id: doc.document_id,
      });
      if (!result.document_id) {
        showError("That document could not be removed.");
        return;
      }
      showToast(
        `Document removed (${result.memories_deleted} memories deleted, ${result.evidence_removed} citations removed).`,
        "success",
      );
      await refreshDocuments();
    });
  });

  actions.append(viewButton, removeButton);
  return el("article", { class: "doc-item" }, head, detail);
}

let unfinishedDocumentIds = new Set();

function renderDocuments(documents) {
  const container = $("#documents-list");
  const count = $("#documents-count");
  const scope = getScope();
  const scopeLabel = [scope.tenant_id, scope.user_id, scope.app_id, scope.namespace]
    .filter(Boolean)
    .join(" / ");
  if (count) {
    const noun = documents.length === 1 ? "document" : "documents";
    count.textContent = `${documents.length} ${noun} for “${scopeLabel}”.`;
  }
  container.replaceChildren();
  const nowUnfinished = new Set(
    documents
      .filter((doc) => doc.status === "pending" || doc.status === "processing")
      .map((doc) => doc.document_id),
  );
  for (const id of unfinishedDocumentIds) {
    if (nowUnfinished.has(id)) continue;
    const doc = documents.find((item) => item.document_id === id);
    if (!doc) continue;
    if (doc.status === "ready") {
      const summary = doc.stats
        ? formatDocumentStats(doc.stats)
        : "processed and ready";
      showToast(`“${doc.title}” ${summary}.`, "success");
    } else if (doc.status === "failed") {
      showToast(
        `“${doc.title}” processing failed${doc.error ? `: ${doc.error}` : "."}`,
        "error",
      );
    }
  }
  unfinishedDocumentIds = nowUnfinished;
  if (!documents.length) {
    container.append(
      el(
        "div",
        { class: "empty-state" },
        el("div", { class: "empty-icon", text: "◇" }),
        el("h2", { text: "No documents yet" }),
        el("p", {
          class: "muted small",
          text: "Upload a Markdown, text, or PDF file or paste document text above.",
        }),
      ),
    );
    return;
  }
  for (const doc of documents) container.append(documentItem(doc));
}

let documentsPollTimer = null;

function scheduleDocumentsPoll(documents) {
  if (documentsPollTimer) {
    window.clearTimeout(documentsPollTimer);
    documentsPollTimer = null;
  }
  const unfinished = documents.some(
    (doc) => doc.status === "pending" || doc.status === "processing",
  );
  if (!unfinished) return;
  documentsPollTimer = window.setTimeout(() => {
    documentsPollTimer = null;
    refreshDocuments({ silent: true }).catch(() => {});
  }, 1500);
}

async function refreshDocuments({ silent = false } = {}) {
  const container = $("#documents-list");
  if (!silent) container.replaceChildren(loadingCard("Loading documents…"));
  try {
    const documents = await api(`/api/documents?${scopeQuery()}`);
    renderDocuments(documents);
    scheduleDocumentsPoll(documents);
  } catch (error) {
    if (silent) return;
    container.replaceChildren(
      el(
        "div",
        { class: "empty-state" },
        el("div", { class: "empty-icon", text: "!" }),
        el("h2", { text: "Could not load documents" }),
        el("p", { class: "muted small", text: error.message }),
      ),
    );
    throw error;
  }
}

/* -------------------------------------------------------------- memories */

let allMemories = [];

function currentFilters() {
  return {
    search: ($("#memories-search")?.value || "").trim().toLowerCase(),
    status: $("#memories-status")?.value || "",
    tag: $("#memories-tag")?.value || "",
  };
}

function memoryMatches(row, filters) {
  if (filters.status && row.status !== filters.status) return false;
  const tags = parseTags(row.tags);
  if (filters.tag && !tags.includes(filters.tag)) return false;
  if (!filters.search) return true;
  const haystack = [
    row.trigger_condition,
    row.lesson,
    row.status,
    row.horizon,
    row.app_id,
    row.user_id,
    row.namespace,
    tags.join(" "),
  ]
    .filter(Boolean)
    .join(" ")
    .toLowerCase();
  return haystack.includes(filters.search);
}

function rebuildTagFilter(rows) {
  const select = $("#memories-tag");
  if (!select) return;
  const previous = select.value;
  const tags = [...new Set(rows.flatMap((row) => parseTags(row.tags)))].sort();
  select.replaceChildren(
    el("option", { value: "", text: "All tags" }),
    ...tags.map((tag) => el("option", { value: tag, text: tag })),
  );
  select.value = tags.includes(previous) ? previous : "";
}

function renderMemories(rows) {
  allMemories = rows;
  rebuildTagFilter(rows);
  applyMemoryFilters();
}

function applyMemoryFilters() {
  const container = $("#memories-table");
  const countLabel = $("#memories-count");
  if (!container) return;

  const filters = currentFilters();
  const rows = allMemories.filter((row) => memoryMatches(row, filters));

  if (countLabel) {
    const scope = getScope();
    const scopeLabel = [scope.tenant_id, scope.user_id, scope.app_id, scope.namespace]
      .filter(Boolean)
      .join(" / ");
    const noun = rows.length === 1 ? "memory" : "memories";
    const filtered = rows.length === allMemories.length ? "" : ` of ${allMemories.length}`;
    countLabel.textContent = `Showing ${rows.length}${filtered} ${noun} for “${scopeLabel}”.`;
  }

  container.replaceChildren();

  if (!allMemories.length) {
    container.append(
      el(
        "div",
        { class: "empty-state" },
        el("div", { class: "empty-icon", text: "◇" }),
        el("h2", { text: "No memories yet" }),
        el("p", { class: "muted small", text: "Add one from the Remember tab." }),
      ),
    );
    return;
  }

  if (!rows.length) {
    container.append(
      el(
        "div",
        { class: "empty-state" },
        el("div", { class: "empty-icon", text: "◇" }),
        el("h2", { text: "No matches" }),
        el("p", { class: "muted small", text: "Try clearing the search or filters." }),
      ),
    );
    return;
  }

  const columns = [
    "Scope",
    "Memory",
    "Details",
    "Actions",
  ];
  const head = el(
    "tr",
    {},
    ...columns.map((label) => el("th", { text: label })),
  );
  const body = el("tbody");
  for (const row of rows) {
    const scope = [row.app_id, row.user_id].filter(Boolean).join(" / ") || "—";
    const details = el(
      "div",
      { class: "memory-details" },
      el(
        "div",
        { class: "memory-badges" },
        statusBadge(row.status),
        el("span", { class: "badge", text: humanize(row.horizon) }),
      ),
      tagList(row.tags, "tag-list compact"),
      el("p", {
        class: "memory-stats muted small",
        text:
          `Salience ${Number(row.salience).toFixed(2)} · ` +
          `Reinforced ${row.reinforcement_count}`,
      }),
      row.expires_at
        ? el("p", {
            class: "memory-stats muted small",
            text: `Expires ${formatDate(row.expires_at)}`,
          })
        : null,
    );
    body.append(
      el(
        "tr",
        {},
        el("td", { class: "cell-scope", "data-label": "Scope", text: scope }),
        el(
          "td",
          { class: "cell-memory", "data-label": "Memory" },
          el("span", { class: "memory-field-label", text: "When" }),
          el("div", { class: "cell-trigger", text: triggerWithoutWhen(row.trigger_condition) }),
          el("span", { class: "memory-field-label", text: "Lesson" }),
          el("div", { class: "cell-lesson", text: row.lesson }),
        ),
        el("td", { class: "cell-details", "data-label": "Details" }, details),
        el("td", { class: "cell-actions", "data-label": "Actions" }, deleteButton(row)),
      ),
    );
  }
  container.append(el("table", { class: "memory-table" }, el("thead", {}, head), body));
}

function deleteButton(row) {
  const button = el("button", {
    type: "button",
    class: "ghost icon-button danger",
    title: `Delete “${row.trigger_condition}”`,
    "aria-label": `Delete “${row.trigger_condition}”`,
  });
  button.innerHTML =
    '<svg viewBox="0 0 24 24" width="16" height="16" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M3 6h18"/><path d="M8 6V4h8v2"/><path d="M19 6l-1 14H6L5 6"/><path d="M10 11v6M14 11v6"/></svg>';
  button.addEventListener("click", () => {
    const confirmed = window.confirm(
      `Delete this memory?\n\n${formatTrigger(row.trigger_condition)}\n${row.lesson}\n\nThis cannot be undone.`,
    );
    if (!confirmed) return;
    withBusy($("#memories-table"), async () => {
      const data = await api("/api/memories/delete", {
        scope: getScope(),
        ids: [row.id],
      });
      if (!data.deleted) {
        showError("That memory could not be deleted.");
        return;
      }
      showToast("Memory deleted.", "success");
      await refreshMemories();
    });
  });
  return button;
}

async function refreshMemories({ silent = false } = {}) {
  const container = $("#memories-table");
  if (!silent) container.replaceChildren(loadingCard("Loading memories…"));
  try {
    const rows = await api(`/api/memories?${scopeQuery()}`);
    renderMemories(rows);
  } catch (error) {
    if (silent) return;
    container.replaceChildren(
      el(
        "div",
        { class: "empty-state" },
        el("div", { class: "empty-icon", text: "!" }),
        el("h2", { text: "Could not load memories" }),
        el("p", { class: "muted small", text: error.message }),
      ),
    );
    throw error;
  }
}

/* ------------------------------------------------------------------- tabs */

const TAB_NAMES = [
  "remember",
  "documents",
  "event",
  "recall",
  "advise",
  "maintenance",
  "memories",
];

function activateTab(name, { focus = false, persist = true } = {}) {
  if (!TAB_NAMES.includes(name)) name = "remember";
  for (const button of $$(".tab")) {
    const active = button.dataset.tab === name;
    button.classList.toggle("active", active);
    button.setAttribute("aria-selected", String(active));
    button.tabIndex = active ? 0 : -1;
    if (active && focus) button.focus();
  }
  for (const panel of $$(".panel")) {
    panel.classList.toggle("active", panel.id === `tab-${name}`);
  }
  if (persist) {
    try {
      localStorage.setItem(TAB_KEY, name);
    } catch (_) {
      /* ignore storage failures */
    }
  }
  if (name === "memories") {
    withBusy($("#tab-memories"), refreshMemories);
  }
  if (name === "documents") {
    withBusy($("#tab-documents"), refreshDocuments);
  }
}

function setupTabs() {
  const buttons = $$(".tab");
  buttons.forEach((button, index) => {
    button.addEventListener("click", () => activateTab(button.dataset.tab));
    button.addEventListener("keydown", (event) => {
      const keys = {
        ArrowRight: (index + 1) % buttons.length,
        ArrowLeft: (index - 1 + buttons.length) % buttons.length,
        Home: 0,
        End: buttons.length - 1,
      };
      if (!(event.key in keys)) return;
      event.preventDefault();
      activateTab(buttons[keys[event.key]].dataset.tab, { focus: true });
    });
  });

  let saved = "remember";
  try {
    saved = localStorage.getItem(TAB_KEY) || "remember";
  } catch (_) {
    /* ignore storage failures */
  }
  activateTab(saved, { persist: false });
}

/* ------------------------------------------------------------------ setup */

function setupSamples() {
  const container = $("#samples");
  for (const sample of SAMPLES) {
    container.append(
      el(
        "button",
        {
          type: "button",
          class: "chip",
          text: sample.length > 70 ? `${sample.slice(0, 70)}…` : sample,
          title: sample,
        },
      ),
    );
  }
  for (const [index, button] of $$("button", container).entries()) {
    button.addEventListener("click", () => {
      const textarea = $("#remember-form textarea");
      textarea.value = SAMPLES[index];
      textarea.focus();
    });
  }
}

function setupFilters() {
  $("#memories-search")?.addEventListener("input", applyMemoryFilters);
  $("#memories-status")?.addEventListener("change", applyMemoryFilters);
  $("#memories-tag")?.addEventListener("change", applyMemoryFilters);
}

function setupDocuments() {
  const fileInput = $("#document-file");
  fileInput?.addEventListener("change", () => {
    const file = fileInput.files?.[0];
    if (!file) return;
    const stem = file.name.replace(/\.[^.]+$/, "");
    const titleInput = $("#document-title");
    const keyInput = $("#document-key");
    if (!titleInput.value.trim()) titleInput.value = stem.replace(/[-_]+/g, " ");
    if (!keyInput.value.trim()) keyInput.value = stem;
  });

  $("#load-document-sample")?.addEventListener("click", () => {
    if (fileInput) fileInput.value = "";
    $("#document-text").value = SAMPLE_DOCUMENT;
    const titleInput = $("#document-title");
    const keyInput = $("#document-key");
    if (!titleInput.value.trim()) titleInput.value = "Refund Policy";
    if (!keyInput.value.trim()) keyInput.value = "refund-policy";
    const kind = $("#document-form select[name='kind']");
    if (kind) kind.value = "policy";
    showToast("Sample policy loaded. Click Ingest document.", "success");
  });
}

function setupForms() {
  $("#document-form").addEventListener("submit", (event) => {
    event.preventDefault();
    const form = event.currentTarget;
    withBusy(form, async () => {
      const data = new FormData(form);
      data.set("scope", JSON.stringify(getScope()));
      showLoading($("#document-result"), "Queueing document for background processing…");
      const result = await apiForm("/api/documents", data);
      renderDocumentIngestResult(result);
      const message =
        result.status === "scheduled"
          ? "Document scheduled for background processing."
          : "Document source ingested.";
      showToast(message, "success");
      await refreshDocuments();
    });
  });

  $("#document-qa-form").addEventListener("submit", (event) => {
    event.preventDefault();
    const form = event.currentTarget;
    withBusy(form, async () => {
      const { question } = formData(form);
      if (!String(question || "").trim()) throw new Error("Enter a question first.");
      showLoading($("#document-qa-result"), "Recalling cited procedures and writing an answer…");
      const data = await api("/api/documents/ask", {
        scope: getScope(),
        question,
        limit: 5,
      });
      renderAdvice(data, $("#document-qa-result"), {
        sourcesTitle: "Document sources",
        emptyTitle: "No matching document rules",
        emptyText: "Upload a document above or try a question closer to its procedures.",
      });
      showToast(
        data.recommendation ? "Answer ready." : "No matching document rules.",
        data.recommendation ? "success" : "error",
      );
    });
  });

  $("#refresh-documents").addEventListener("click", () => {
    withBusy($("#tab-documents"), refreshDocuments);
  });

  $("#advise-form").addEventListener("submit", (event) => {
    event.preventDefault();
    const form = event.currentTarget;
    withBusy(form, async () => {
      const { situation, limit } = formData(form);
      showLoading($("#advise-result"), "Recalling lessons and writing a recommendation…");
      const data = await api("/api/advise", {
        scope: getScope(),
        situation,
        limit: Number(limit),
      });
      renderAdvice(data);
      showToast("Recommendation ready.", "success");
    });
  });

  $("#recall-form").addEventListener("submit", (event) => {
    event.preventDefault();
    const form = event.currentTarget;
    withBusy(form, async () => {
      const { query, limit } = formData(form);
      showLoading($("#recall-result"), "Searching memories…");
      const data = await api("/api/recall", {
        scope: getScope(),
        query,
        limit: Number(limit),
      });
      renderHits(data.hits, data.block);
      showToast(`${data.hits.length} lesson${data.hits.length === 1 ? "" : "s"} recalled.`, "success");
    });
  });

  $("#remember-form").addEventListener("submit", (event) => {
    event.preventDefault();
    const form = event.currentTarget;
    withBusy(form, async () => {
      const { text } = formData(form);
      showLoading($("#remember-result"), "Extracting a lesson and tags…");
      const data = await api("/api/remember", { scope: getScope(), text });
      renderIngestResult(data);
      showToast("Memory processed.", "success");
    });
  });

  $("#event-form").addEventListener("submit", (event) => {
    event.preventDefault();
    const form = event.currentTarget;
    const mode = event.submitter?.value || "save";
    withBusy(form, async () => {
      const { title, description, location, attendees, event_type } = formData(form);
      const body = {
        scope: getScope(),
        event_type,
        title,
        description,
        location,
        attendees,
      };
      const container = $("#event-result");
      if (mode === "advise") {
        showLoading(container, "Reading the event and writing advice…");
        const data = await api("/api/event/advise", body);
        const advice = el("div", {});
        container.replaceChildren(
          el(
            "div",
            { class: "card" },
            el("h2", { text: "Situation" }),
            el("p", { class: "muted small", text: data.situation }),
          ),
          advice,
        );
        renderAdvice(data, advice);
        showToast("Advice ready.", "success");
      } else {
        showLoading(container, "Saving event memories…");
        const result = await api("/api/event", body);
        const saved = el("div", { class: "card" }, el("h2", { text: "Event saved" }));
        const added = result.added?.length ?? 0;
        const skipped = result.skipped_reason;
        saved.append(
          el("p", {
            class: "muted small",
            text: skipped
              ? `The event was skipped (${skipped}).`
              : `${added} memor${added === 1 ? "y" : "ies"} added from this event.`,
          }),
        );
        container.replaceChildren(saved);
        showToast("Event processed.", "success");
      }
    });
  });

  $("#refresh-memories").addEventListener("click", () => {
    withBusy($("#tab-memories"), refreshMemories);
  });

  for (const [selector, kind, path, label] of [
    ["#consolidate", "consolidate", "/api/consolidate", "Consolidating memories…"],
    ["#prune", "prune", "/api/prune", "Pruning old memories…"],
  ]) {
    $(selector).addEventListener("click", () => {
      withBusy($("#tab-maintenance"), async () => {
        showLoading($("#maintenance-result"), label);
        const data = await api(path, getScope());
        renderMaintenanceResult(kind, data);
        showToast(kind === "prune" ? "Pruned." : "Consolidated.", "success");
      });
    });
  }
}

const DEMO_BANNER_STORAGE_KEY = "marma.demoBannerCollapsedStart";

function setDemoBannerCollapsed(collapsed) {
  const banner = $("#demo-banner");
  const toggle = $("#demo-banner-toggle");
  const body = $("#demo-banner-body");
  const icon = $("#demo-banner-icon");
  if (!banner || !toggle || !body) return;
  banner.dataset.collapsed = collapsed ? "true" : "false";
  toggle.setAttribute("aria-expanded", String(!collapsed));
  const label = collapsed ? "Show demo notice" : "Collapse demo notice";
  toggle.setAttribute("aria-label", label);
  toggle.setAttribute("title", label);
  body.hidden = collapsed;
  if (icon) icon.textContent = collapsed ? "!" : "×";
}

function setupDemoBanner(config) {
  const banner = $("#demo-banner");
  const toggle = $("#demo-banner-toggle");
  if (!banner || !toggle) return;
  const startId = String(config.start_id || "");
  let seenThisStart = false;
  try {
    seenThisStart = Boolean(startId) && localStorage.getItem(DEMO_BANNER_STORAGE_KEY) === startId;
  } catch (_) {
    seenThisStart = false;
  }
  banner.hidden = false;
  // Expand once when the server starts; later page loads during the same run start collapsed.
  setDemoBannerCollapsed(seenThisStart);
  if (!seenThisStart && startId) {
    try {
      localStorage.setItem(DEMO_BANNER_STORAGE_KEY, startId);
    } catch (_) {
      /* ignore storage errors */
    }
  }
  toggle.addEventListener("click", () => {
    setDemoBannerCollapsed(banner.dataset.collapsed !== "true");
  });
}

async function loadConfig() {
  const target = $("#config");
  try {
    const config = await getApiConfig();
    setupDemoBanner(config);
    target.replaceChildren(
      el("span", { class: "status-dot online", "aria-hidden": "true" }),
      el("span", { class: "config-item", title: config.db_path, text: shortPath(config.db_path) }),
      el("span", { class: "config-item", title: config.llm_model, text: `llm ${config.llm_model}` }),
      el("span", {
        class: "config-item",
        title: config.embedding_model,
        text: `embed ${config.embedding_model}`,
      }),
    );
  } catch (error) {
    target.replaceChildren(
      el("span", { class: "status-dot offline", "aria-hidden": "true" }),
      el("span", { text: "API unavailable" }),
    );
    throw error;
  }
}

function shortPath(path) {
  if (!path) return "db —";
  const parts = String(path).split("/");
  return parts.length > 2 ? `…/${parts.slice(-2).join("/")}` : String(path);
}

document.addEventListener("DOMContentLoaded", () => {
  setupTheme();
  loadScope();
  setupTabs();
  setupSamples();
  setupFilters();
  setupDocuments();
  setupForms();
  loadConfig().catch(() => {
    /* the offline indicator is already shown */
  });
});

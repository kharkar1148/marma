const SCOPE_KEY = "marma.console.scope";

const SAMPLES = [
  "Flights booked through the corporate portal are reimbursed only if they're economy class and booked at least 14 days ahead.",
  "My sister's birthday is on March 9, and she likes peonies more than roses.",
  "When I travel to Lisbon, the 28 tram is the fastest way to reach Alfama, but it gets packed after 10am.",
  "Dinner reservations at the place near the office need to be made 48 hours ahead, or the host won't hold the table.",
  "The gym membership auto-renews on the 1st of each month, so cancel before the 25th to avoid the charge.",
  "Our Q3 offsite budget capped at $4,000 per person, and anything over needs a VP sign-off before booking.",
  "When packing for a trip longer than a week, do laundry midway instead of bringing extra clothes; the hotel laundry is expensive.",
  "My partner gets anxious on overnight flights, so book aisle seats with extra legroom and avoid early-morning departures.",
  "The Thursday team standup moved to 9:30am, and remote folks join by video; the agenda is shared in the channel the night before.",
  "Keep receipts for any client lunch over $75, since finance audits them quarterly and the policy requires attendee names.",
];

const $ = (selector, root = document) => root.querySelector(selector);

function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (value === undefined || value === null) continue;
    if (key === "class") node.className = value;
    else if (key === "text") node.textContent = value;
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

function getScope() {
  return {
    tenant_id: $("#scope-tenant").value.trim() || "demo",
    user_id: $("#scope-user").value.trim() || null,
    app_id: $("#scope-app").value.trim() || null,
    namespace: $("#scope-namespace").value.trim() || "default",
  };
}

function loadScope() {
  const saved = JSON.parse(localStorage.getItem(SCOPE_KEY) || "{}");
  $("#scope-tenant").value = saved.tenant_id || "demo";
  $("#scope-user").value = saved.user_id || "";
  $("#scope-app").value = saved.app_id || "support-bot";
  $("#scope-namespace").value = saved.namespace || "default";
  for (const input of document.querySelectorAll(".scope-card input")) {
    input.addEventListener("change", () => localStorage.setItem(SCOPE_KEY, JSON.stringify(getScope())));
  }
}

async function api(path, body) {
  const options =
    body === undefined
      ? {}
      : {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        };
  const response = await fetch(path, options);
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || response.statusText);
  return data;
}

let toastTimer;
function showError(message) {
  const toast = $("#toast");
  toast.textContent = message;
  toast.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => (toast.hidden = true), 6000);
}

function setBusy(form, busy) {
  for (const button of form.querySelectorAll("button")) button.disabled = busy;
}

async function withBusy(form, action) {
  setBusy(form, true);
  try {
    await action();
  } catch (error) {
    showError(error.message);
  } finally {
    setBusy(form, false);
  }
}

function jsonBlock(data) {
  return el("pre", { text: JSON.stringify(data, null, 2) });
}

function statusBadge(status) {
  return el("span", { class: `badge ${status}`, text: status });
}

function scoreBar(score) {
  const width = Math.max(0, Math.min(1, score)) * 100;
  const bar = el("span", {});
  bar.style.width = `${width}%`;
  return el(
    "div",
    { class: "score" },
    el("span", { text: score.toFixed(3) }),
    el("div", { class: "bar" }, bar),
  );
}

function memoryCard(record, { source, score, cited = false } = {}) {
  const meta = el(
    "div",
    { class: "meta" },
    statusBadge(record.status),
    el("span", { class: "badge", text: record.horizon }),
    el("span", { class: "badge", text: `salience ${record.salience.toFixed(2)}` }),
    el("span", { class: "badge", text: `reinforced ${record.reinforcement_count}×` }),
    source ? el("span", { class: "badge", text: source }) : null,
    cited ? el("span", { class: "badge cited", text: "cited" }) : null,
    score !== undefined ? scoreBar(score) : null,
  );
  return el(
    "div",
    { class: cited ? "memory cited" : "memory" },
    el("div", { class: "trigger", text: `When ${record.trigger_condition}` }),
    el("div", { class: "lesson", text: record.lesson }),
    meta,
  );
}

function renderHits(container, hits, block) {
  container.replaceChildren();
  if (!hits.length) {
    container.append(el("div", { class: "card empty", text: "No matching memories." }));
    return;
  }
  const card = el("div", { class: "card" }, el("h3", { text: `${hits.length} matching lesson(s)` }));
  for (const hit of hits) {
    card.append(memoryCard(hit.record, { source: hit.source, score: hit.score }));
  }
  container.append(card);
  container.append(
    el("div", { class: "card" }, el("h3", { text: "Prompt block" }), el("pre", { text: block })),
  );
}

function renderAdvice(data, container = $("#advise-result")) {
  container.replaceChildren();

  if (!data.recommendation) {
    container.append(
      el("div", { class: "card empty", text: "No relevant memories, so there is nothing to recommend yet." }),
    );
    return;
  }

  const { recommendation, sources } = data;
  const cited = new Set(recommendation.memory_ids);

  const steps = recommendation.steps.length
    ? el(
        "ol",
        {},
        ...recommendation.steps.map((step) => el("li", { text: step })),
      )
    : el("div", { class: "muted small", text: "No concrete steps were suggested." });

  container.append(
    el(
      "div",
      { class: "card recommendation" },
      el("h3", { text: "Recommendation" }),
      el("p", { class: "lead", text: recommendation.recommendation }),
      steps,
    ),
  );

  const sourceCard = el(
    "div",
    { class: "card" },
    el("h3", { text: "Memories consulted" }),
    el("p", { class: "muted small", text: "Highlighted lessons were cited in the recommendation." }),
  );
  for (const hit of sources) {
    sourceCard.append(
      memoryCard(hit.record, {
        source: hit.source,
        score: hit.score,
        cited: cited.has(hit.record.id),
      }),
    );
  }
  container.append(sourceCard);
}

function renderMemories(rows) {
  const container = $("#memories-table");
  container.replaceChildren();
  if (!rows.length) {
    container.append(el("div", { class: "empty", text: "No memories yet for this tenant." }));
    return;
  }
  const head = el(
    "tr",
    {},
    ...["Scope", "Status", "Horizon", "Trigger", "Lesson", "Salience", "Reinforced", "Expires"].map(
      (label) => el("th", { text: label }),
    ),
  );
  const body = el("tbody");
  for (const row of rows) {
    const scope = [row.app_id, row.user_id].filter(Boolean).join(" / ") || "—";
    body.append(
      el(
        "tr",
        {},
        el("td", { text: scope }),
        el("td", {}, statusBadge(row.status)),
        el("td", { text: row.horizon }),
        el("td", { text: row.trigger_condition }),
        el("td", { text: row.lesson }),
        el("td", { text: row.salience.toFixed(2) }),
        el("td", { text: String(row.reinforcement_count) }),
        el("td", { text: row.expires_at ? row.expires_at.slice(0, 16).replace("T", " ") : "—" }),
      ),
    );
  }
  container.append(el("table", {}, el("thead", {}, head), body));
}

async function refreshMemories() {
  const tenant = encodeURIComponent(getScope().tenant_id);
  renderMemories(await api(`/api/memories?tenant_id=${tenant}`));
}

function setupTabs() {
  for (const button of document.querySelectorAll(".tab")) {
    button.addEventListener("click", async () => {
      for (const other of document.querySelectorAll(".tab, .panel")) {
        other.classList.remove("active");
      }
      button.classList.add("active");
      $(`#tab-${button.dataset.tab}`).classList.add("active");
      if (button.dataset.tab === "memories") await withBusy($("#tab-memories"), refreshMemories);
    });
  }
}

function setupSamples() {
  const container = $("#samples");
  for (const sample of SAMPLES) {
    container.append(
      el("button", {
        type: "button",
        class: "chip",
        text: sample.length > 70 ? `${sample.slice(0, 70)}…` : sample,
        title: sample,
      }),
    );
  }
  for (const [index, button] of container.querySelectorAll("button").entries()) {
    button.addEventListener("click", () => {
      $("#remember-form textarea").value = SAMPLES[index];
    });
  }
}

function setupForms() {
  $("#advise-form").addEventListener("submit", (event) => {
    event.preventDefault();
    const form = event.currentTarget;
    withBusy(form, async () => {
      const { situation, limit } = formData(form);
      const data = await api("/api/advise", { scope: getScope(), situation, limit: Number(limit) });
      renderAdvice(data);
    });
  });

  $("#recall-form").addEventListener("submit", (event) => {
    event.preventDefault();
    const form = event.currentTarget;
    withBusy(form, async () => {
      const { query, limit } = formData(form);
      const data = await api("/api/recall", { scope: getScope(), query, limit: Number(limit) });
      renderHits($("#recall-result"), data.hits, data.block);
    });
  });

  $("#remember-form").addEventListener("submit", (event) => {
    event.preventDefault();
    const form = event.currentTarget;
    withBusy(form, async () => {
      const { text } = formData(form);
      const data = await api("/api/remember", { scope: getScope(), text });
      $("#remember-result").replaceChildren(el("div", { class: "card" }, el("h3", { text: "Result" }), jsonBlock(data)));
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
        const data = await api("/api/event/advise", body);
        const advice = el("div", {});
        container.replaceChildren(
          el("p", { class: "muted small", text: `Situation: ${data.situation}` }),
          advice,
        );
        renderAdvice(data, advice);
      } else {
        const result = await api("/api/event", body);
        container.replaceChildren(el("div", { class: "card" }, el("h3", { text: "Saved" }), jsonBlock(result)));
      }
    });
  });

  $("#refresh-memories").addEventListener("click", () => {
    withBusy($("#tab-memories"), refreshMemories);
  });

  for (const [id, path] of [
    ["#consolidate", "/api/consolidate"],
    ["#prune", "/api/prune"],
  ]) {
    $(id).addEventListener("click", () => {
      withBusy($("#tab-maintenance"), async () => {
        const data = await api(path, getScope());
        $("#maintenance-result").replaceChildren(
          el("div", { class: "card" }, el("h3", { text: path.split("/").pop() }), jsonBlock(data)),
        );
      });
    });
  }
}

async function loadConfig() {
  const config = await api("/api/config");
  $("#config").textContent = `db: ${config.db_path} · llm: ${config.llm_model} · embeddings: ${config.embedding_model}`;
}

document.addEventListener("DOMContentLoaded", () => {
  loadScope();
  setupTabs();
  setupSamples();
  setupForms();
  loadConfig().catch((error) => showError(error.message));
});

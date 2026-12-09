"use strict";

const byId = (id) => document.getElementById(id);
const form = byId("search-form");
const answerButton = byId("answer-button");
const views = new Set(["search", "evaluation", "system"]);
let navigation = 0;
let previewSequence = 0;

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

async function api(path, body) {
  const options = body === undefined ? {} : {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify(body),
  };
  const response = await fetch("/api/v1/" + path, options);
  const data = await response.json();
  if (!response.ok) {
    throw new Error(typeof data.detail === "string" ? data.detail : "Check the query and filter values.");
  }
  return data;
}

function status(id, text, error = false) {
  const node = byId(id);
  node.textContent = text;
  node.hidden = !text;
  node.classList.toggle("error", error);
}

function requestBody() {
  const fields = new FormData(form);
  const filters = {};
  for (const name of ["dataset", "source", "tag", "published_from", "published_to"]) {
    if (fields.get(name)) filters[name] = fields.get(name);
  }
  const body = {query: fields.get("query"), mode: fields.get("mode"), filters};
  if (fields.get("top_k")) body.top_k = Number(fields.get("top_k"));
  return body;
}

function documentButton(title, id) {
  const button = element("button", title, "link-button");
  button.type = "button";
  button.addEventListener("click", () => preview(id, title));
  return button;
}

function sourceLink(url) {
  if (!url) return null;
  try {
    const parsed = new URL(url);
    if (!["http:", "https:"].includes(parsed.protocol)) return null;
    const link = element("a", "Original source ↗");
    link.href = parsed.href;
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    return link;
  } catch {
    return null;
  }
}

function metadata(doc) {
  return [doc.source, doc.dataset, doc.published, ...doc.tags].filter(Boolean).join(" · ");
}

async function preview(id, title) {
  const sequence = ++previewSequence;
  const dialog = byId("document-preview");
  const content = byId("document-body");
  byId("document-title").textContent = title;
  content.replaceChildren(element("p", "Loading document…"));
  if (!dialog.open) dialog.showModal();
  try {
    const doc = await api("documents/" + encodeURIComponent(id));
    if (sequence !== previewSequence) return;
    content.replaceChildren(element("p", metadata(doc), "subtle"), element("p", doc.text));
    if (doc.embedding_truncated) {
      content.append(element("p", "The embedding model used the beginning of this document.", "subtle"));
    }
    const link = sourceLink(doc.source_url);
    if (link) content.append(link);
    if (doc.original_id) content.append(element("p", "Source ID " + doc.original_id, "subtle"));
  } catch (error) {
    if (sequence === previewSequence) content.replaceChildren(element("p", error.message, "error"));
  }
}

function resultCard(result, scoreType, indexing) {
  const item = element("li", undefined, "card");
  const content = element("div", undefined, "result-body");
  const title = element("h3");
  title.append(documentButton(result.title, result.id));
  const scores = [scoreType + " " + result.score.toPrecision(4)];
  if (result.keyword_rank) scores.push("Keyword rank " + result.keyword_rank);
  if (result.semantic_rank) scores.push("Semantic rank " + result.semantic_rank);
  content.append(title, element("p", metadata(result), "subtle"), element("p", result.preview),
    element("p", scores.join(" · "), "score-line"));
  if (result.best_passage) {
    content.append(element("p", "Best matching passage", "subtle"),
      element("blockquote", result.best_passage.text, "passage"));
  } else if (result.embedding_truncated && indexing === "document") {
    content.append(element("p", "Document embedding truncated", "subtle"));
  }
  const link = sourceLink(result.source_url);
  if (link) content.append(link);
  item.append(element("span", String(result.rank), "rank"), content);
  return item;
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const button = form.querySelector("[type=submit]");
  button.disabled = true;
  byId("results").replaceChildren();
  byId("search-meta").textContent = "";
  status("search-status", "Searching the index…");
  try {
    const data = await api("search", requestBody());
    byId("results").replaceChildren(...data.results.map((result) => resultCard(result, data.score_type, data.semantic_indexing)));
    byId("search-meta").textContent =
      data.count + " returned · " + data.latency_ms.toFixed(1) + " ms · cache " + data.cache_status;
    status("search-status", data.count ? "" : "No results match this query and filter combination.");
  } catch (error) {
    status("search-status", error.message, true);
  } finally {
    button.disabled = false;
  }
});

const passageMode = byId("strategy-note").dataset.semanticIndexing === "passage";
const strategies = {
  keyword: "Matches query terms using Elasticsearch BM25 with boosted titles.",
  semantic: passageMode
    ? "Ranks documents by cosine similarity of their best matching passage."
    : "Ranks documents by cosine similarity of their document embedding.",
  hybrid: passageMode
    ? "Fuses keyword ranks with document ranks from best matching passages."
    : "Fuses keyword ranks with ranks from document embeddings.",
};

form.addEventListener("change", (event) => {
  if (event.target.name === "mode") byId("strategy-note").textContent = strategies[event.target.value];
});

answerButton.addEventListener("click", async () => {
  if (!form.reportValidity()) return;
  answerButton.disabled = true;
  byId("answer-text").textContent = "";
  byId("citations").replaceChildren();
  status("answer-status", "Generating an answer from retrieved sources…");
  try {
    const data = await api("answer", requestBody());
    byId("answer-text").textContent = data.text;
    byId("citations").replaceChildren(...data.citations.map((citation) => {
      const row = element("li");
      row.append(documentButton(citation.identifier + " · " + citation.title, citation.document_id));
      return row;
    }));
    status("answer-status", "");
  } catch (error) {
    status("answer-status", error.message, true);
  } finally {
    answerButton.disabled = false;
  }
});

async function filters() {
  try {
    const data = await api("filters");
    for (const [select, key] of Object.entries({dataset: "datasets", source: "sources", tag: "tags"})) {
      const control = byId(select);
      const selected = control.value;
      control.replaceChildren(control.options[0]);
      data[key].forEach((value) => control.add(new Option(value, value)));
      if (data[key].includes(selected)) control.value = selected;
    }
    status("filter-note", "");
  } catch (error) {
    status("filter-note", error.message, true);
  }
}

function detailCard(title, entries) {
  const card = element("section", undefined, "card");
  const list = element("dl");
  for (const [name, value] of entries) {
    list.append(element("dt", name), element("dd", String(value ?? "Unavailable")));
  }
  card.append(element("h2", title), list);
  return card;
}

function table(title, columns, rows) {
  const wrap = element("section", undefined, "card table-wrapper");
  const data = element("table");
  const head = element("thead");
  const heading = element("tr");
  columns.forEach((value) => {
    const th = element("th", value);
    th.scope = "col";
    heading.append(th);
  });
  head.append(heading);
  const body = element("tbody");
  rows.forEach((row) => {
    const tr = element("tr");
    row.forEach((value, i) => {
      const cell = element(i ? "td" : "th", String(value));
      if (!i) cell.scope = "row";
      tr.append(cell);
    });
    body.append(tr);
  });
  data.append(head, body);
  wrap.append(element("h2", title), data);
  return wrap;
}

async function evaluation(sequence, node) {
  const state = await api("evaluation/latest");
  if (sequence !== navigation) return;
  if (!state.available) {
    node.replaceChildren(element("p", "No evaluation is available. Run the evaluation CLI to populate this view.", "card empty"));
    return;
  }
  const data = state.evaluation;
  const panels = element("div", undefined, "panels");
  panels.append(detailCard("Benchmark", [
    ["Dataset", data.dataset + " / " + data.split], ["Documents", data.documents],
    ["Queries evaluated", data.queries + " / " + data.split_queries],
    ["Completed", new Date(data.timestamp).toLocaleString()], ["Embedding model", data.model],
  ]), detailCard("Run settings", [
    ["Elasticsearch", data.elasticsearch], ["Device", data.device],
    ["Hybrid pool", data.candidate_pool], ["ANN candidates", data.ann_candidates],
    ["Cache", data.cache], ["Warm-up per mode", data.warmup_per_mode],
  ]));
  if (data.passage) {
    panels.append(detailCard("Passage index", [
      ["Parents", data.passage.parents], ["Passages", data.passage.passages],
      ["Token budget", data.passage.size], ["Overlap", data.passage.overlap],
      ["ANN candidates", data.passage.ann_candidates],
    ]));
  }
  const labels = Object.keys(Object.values(data.modes)[0].metrics);
  const names = {
    keyword: "BM25",
    semantic: data.paired_comparison ? "Document semantic" : "Semantic",
    hybrid: data.paired_comparison ? "Document hybrid" : "Hybrid",
    passage_semantic: "Passage semantic", passage_hybrid: "Passage hybrid",
  };
  const rows = Object.entries(data.modes).map(([mode, run]) => [
    names[mode] ?? mode, ...labels.map((label) => run.metrics[label].toFixed(3)),
    run.mean_ms?.toFixed(1) ?? "—", run.p50_ms.toFixed(1), run.p95_ms.toFixed(1),
  ]);
  const signed = (value, places) => (value > 0 ? "+" : "") + value.toFixed(places);
  const intervalLabel = (bounds) => {
    if (!Array.isArray(bounds) || bounds.length !== 2 ||
        !bounds.every(Number.isFinite) || bounds[0] > bounds[1]) return "Unavailable";
    const [lower, upper] = bounds;
    const includesZero = lower <= 0 && upper >= 0;
    return "[" + signed(lower, 4) + ", " + signed(upper, 4) + "]" +
      (includesZero ? " · includes zero" : "");
  };
  const changes = data.paired_comparison && Object.entries(data.paired_comparison.modes)
    .map(([mode, change]) => [
      names["passage_" + mode], signed(change.mean_delta, 4), intervalLabel(change.ci95),
      signed(data.modes["passage_" + mode].p95_ms - data.modes[mode].p95_ms, 1),
      change.improved, change.degraded, change.unchanged,
    ]);
  node.replaceChildren(panels, table("Retrieval comparison",
    ["Strategy", ...labels, "Mean ms", "p50 ms", "p95 ms"], rows), element("p", data.methodology, "subtle"));
  if (changes) node.append(table("Change from document retrieval",
    ["Strategy", "Δ nDCG@10", "Paired 95% bootstrap interval", "Δ p95 ms", "Improved", "Degraded", "Unchanged"], changes));
}

async function system(sequence, node) {
  const data = await api("stats");
  if (sequence !== navigation) return;
  const cards = element("div", undefined, "panels");
  const cache = data.search.cache;
  cards.append(detailCard("Search infrastructure", [
    ["Elasticsearch", data.elasticsearch], ["Index", data.index], ["Index status", data.index_status],
    ["Documents", data.documents], ["Semantic indexing", data.semantic_indexing], ["Embedding model", data.model], ["Model status", data.model_status],
  ]), detailCard("Runtime", [
    ["Cache", cache.enabled ? "Enabled" : "Disabled"], ["Cache hits", cache.hits],
    ["Cache misses", cache.misses], ["Cache entries", cache.entries],
    ["Hybrid candidate pool", data.search.candidate_pool], ["RRF rank constant", data.search.rrf_constant],
    ["Answer provider", data.provider.provider], ["Provider configured", data.provider.ready ? "Yes" : "No"],
  ]));
  if (data.passage) cards.append(detailCard("Passage index", [
    ["Index", data.passage.index], ["Status", data.passage.status],
    ["Parents", data.passage.parents], ["Passages", data.passage.passages],
  ]));
  const rows = Object.entries(data.search.searches).map(([mode, count]) => [
    mode, count, data.search.mean_recent_ms[mode].toFixed(2),
  ]);
  node.replaceChildren(cards, rows.length ? table("Search activity", ["Strategy", "Searches", "Recent mean ms"], rows)
    : element("p", "No successful searches since the app started.", "card empty"));
}

async function showView() {
  const fragment = location.hash.slice(1);
  if (fragment === "main") return;
  const active = views.has(fragment) ? fragment : "search";
  const sequence = ++navigation;
  for (const view of views) byId(view).hidden = view !== active;
  document.querySelectorAll("nav a").forEach((link) => {
    if (link.hash === "#" + active) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  });
  if (active === "search") {
    await filters();
    return;
  }
  const node = byId(active + "-content");
  node.replaceChildren(element("p", "Loading…", "card empty"));
  try {
    await (active === "evaluation" ? evaluation : system)(sequence, node);
  } catch (error) {
    if (sequence === navigation) node.replaceChildren(element("p", error.message, "card empty error"));
  }
}

window.addEventListener("hashchange", showView);
showView();

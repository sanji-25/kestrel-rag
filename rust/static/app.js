const state = {
  activeTab: "search",
  modality: "all",
  rerank: true,
  weights: { bm25: 1.0, dense: 1.0, clip: 0.6 },
  topK: 8,
  mmrLambda: 1.0, // 1.0 means disabled
  maxPerFile: null,
  watching: false,
  watchedDir: null,
  watchers: [],
  presets: [],
  clearArmed: false,
  clearTimer: null,
  lastHits: [],
  citationToChunkId: new Map(),
  activeSessionId: null,
  ragAbort: null,
};

const el = (id) => document.getElementById(id);
let lastFocusedBeforeModal = null;

async function consumeSse(res, onEvent) {
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  const dispatchBlock = (block) => {
    let eventName = "message";
    const dataLines = [];
    for (const line of block.split("\n")) {
      if (line.startsWith("event:")) eventName = line.slice(6).trim();
      else if (line.startsWith("data:")) dataLines.push(line.slice(5).trim());
    }
    if (dataLines.length === 0) return;
    onEvent(eventName, dataLines.join("\n"));
  };

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let boundary;
    while ((boundary = buffer.indexOf("\n\n")) !== -1) {
      const block = buffer.slice(0, boundary);
      buffer = buffer.slice(boundary + 2);
      dispatchBlock(block);
    }
  }
  if (buffer.trim()) dispatchBlock(buffer);
}

function normalizePathInput(raw) {
  const trimmed = (raw || "").trim();
  return trimmed.length > 1 ? trimmed.replace(/\/+$/, "") : trimmed;
}

function formatBytes(bytes) {
  if (!Number.isFinite(bytes) || bytes <= 0) return "0 KB";
  const units = ["B", "KB", "MB", "GB"];
  let val = bytes;
  let i = 0;
  while (val >= 1024 && i < units.length - 1) {
    val /= 1024;
    i += 1;
  }
  return i === 0 ? `${val} B` : `${val.toFixed(1)} ${units[i]}`;
}

function escapeHtml(text) {
  return String(text ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function highlightQuery(text, query) {
  const safe = escapeHtml(text);
  const terms = Array.from(
    new Set(
      (query || "")
        .split(/[^a-zA-Z0-9_]+/)
        .map((t) => t.trim())
        .filter((t) => t.length >= 2)
    )
  ).slice(0, 12);

  if (terms.length === 0) return safe;
  const escaped = terms.map((t) => t.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
  const re = new RegExp(`(${escaped.join("|")})`, "gi");
  return safe.replace(re, "<mark>$1</mark>");
}

function formatScore(val, digits = 3) {
  if (val === null || val === undefined || Number.isNaN(Number(val))) return null;
  return Number(val).toFixed(digits);
}

/* ── Tabs ──────────────────────────────────────────────────────────────── */
function switchTab(tab) {
  state.activeTab = tab;
  const mapping = {
    search: ["tab-search", "workspace"],
    explorer: ["tab-explorer", "explorer-view"],
    analytics: ["tab-analytics", "analytics-view"],
  };
  Object.entries(mapping).forEach(([key, [btnId, viewId]]) => {
    const active = key === tab;
    el(btnId).classList.toggle("is-active", active);
    el(btnId).setAttribute("aria-selected", String(active));
    el(viewId).hidden = !active;
  });

  if (tab === "explorer") fetchExplorer();
  if (tab === "analytics") fetchAnalytics();
}

/* ── Optional Auth Modal ───────────────────────────────────────────────── */
function openAuthModal(message = "") {
  const modal = el("auth-modal");
  const err = el("auth-error");
  if (message) {
    err.hidden = false;
    err.textContent = message;
  } else {
    err.hidden = true;
    err.textContent = "";
  }
  if (modal.hidden) {
    modal.hidden = false;
    el("auth-key-input").focus();
  }
}

function closeAuthModal() {
  el("auth-modal").hidden = true;
  el("auth-error").hidden = true;
  el("auth-key-input").value = "";
}

async function handleAuthLogin(event) {
  event.preventDefault();
  const key = el("auth-key-input").value.trim();
  const btn = el("auth-submit-btn");
  const errBox = el("auth-error");
  if (!key) {
    openAuthModal("Enter the server API key.");
    return;
  }
  btn.disabled = true;
  btn.textContent = "Unlocking…";
  errBox.hidden = true;
  try {
    const res = await fetch("/api/auth/login", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ api_key: key }),
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
    closeAuthModal();
    await fetchHealth();
    await fetchPresets();
  } catch (err) {
    openAuthModal(err.message || "Invalid API key.");
  } finally {
    btn.disabled = false;
    btn.textContent = "Unlock";
  }
}

async function handleAuthLogout() {
  try {
    await fetch("/api/auth/logout", { method: "POST" });
  } finally {
    el("lock-btn").hidden = true;
    await fetchHealth();
  }
}

/* ── Health & Ingestion ────────────────────────────────────────────────── */
async function fetchHealth() {
  const pill = el("health-pill");
  const label = el("health-label");
  try {
    const res = await fetch("/api/health");
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();

    if (data.auth_required && !data.authenticated) {
      pill.classList.remove("is-healthy");
      pill.classList.add("is-error");
      label.textContent = "Locked";
      el("lock-btn").hidden = true;
      openAuthModal();
      return false;
    }

    closeAuthModal();
    el("lock-btn").hidden = !data.auth_required;
    pill.classList.remove("is-error");
    pill.classList.add("is-healthy");
    const backend = data.models?.backend === "mock" ? "Mock" : "ONNX";
    label.textContent = `Online · ${backend}`;
    pill.title = `Dense: ${data.models?.dense_model} (${data.models?.dense_state})\nCLIP: ${data.models?.clip_image_model} (${data.models?.clip_image_state})\nReranker: ${data.models?.reranker_model} (${data.models?.reranker_state})`;

    el("stat-files").textContent = String(data.index?.file_count ?? 0);
    el("stat-chunks").textContent = String(data.index?.chunk_count ?? 0);
    el("stat-images").textContent = String(data.index?.image_count ?? 0);
    el("stat-db-size").textContent = formatBytes(data.index?.db_size_bytes ?? 0);

    const watch = data.watcher || {};
    state.watchers = Array.isArray(watch.watchers)
      ? watch.watchers
      : watch.active && watch.directory
        ? [{ directory: watch.directory, events_processed: watch.events_processed || 0 }]
        : [];
    state.watching = state.watchers.length > 0;
    state.watchedDir = state.watchers[0]?.directory || null;
    updateWatchUi();

    const dirInput = el("ingest-dir-input");
    if (!dirInput.value && data.index?.roots?.length > 0) {
      dirInput.value = data.index.roots[0];
      updateWatchButtonForInput();
    }
    return true;
  } catch (err) {
    pill.classList.remove("is-healthy");
    pill.classList.add("is-error");
    label.textContent = "Offline";
    pill.title = String(err);
    return false;
  }
}

function isInputWatched() {
  const target = normalizePathInput(el("ingest-dir-input").value);
  if (!target) return false;
  return state.watchers.some((w) => normalizePathInput(w.directory) === target);
}

function updateWatchButtonForInput() {
  const watchBtn = el("watch-btn");
  const watchingCurrent = isInputWatched();
  watchBtn.textContent = watchingCurrent ? "Stop Watch" : "Watch";
  watchBtn.classList.toggle("is-active", watchingCurrent);
  watchBtn.setAttribute("aria-pressed", String(watchingCurrent));
}

function updateWatchUi() {
  const watchPill = el("watch-pill");
  const watchLabel = el("watch-label");
  const watchList = el("watch-list");

  if (state.watchers.length > 0) {
    watchPill.hidden = false;
    watchPill.classList.add("is-watching");
    if (state.watchers.length === 1) {
      const folder = state.watchers[0].directory.split("/").pop() || "active";
      watchLabel.textContent = `Watching · ${folder}`;
    } else {
      watchLabel.textContent = `Watching · ${state.watchers.length} dirs`;
    }

    watchList.hidden = false;
    watchList.innerHTML = `<span class="watch-list-label">Watching</span>`;
    state.watchers.forEach((w) => {
      const folder = w.directory.split("/").filter(Boolean).pop() || w.directory;
      const chip = document.createElement("span");
      chip.className = "watch-chip";
      chip.title = `${w.directory} (${w.events_processed || 0} sync event(s))`;
      chip.innerHTML = `<span class="watch-chip-name">${escapeHtml(folder)}</span>`;
      const removeBtn = document.createElement("button");
      removeBtn.type = "button";
      removeBtn.className = "watch-chip-remove";
      removeBtn.setAttribute("aria-label", `Stop watching ${w.directory}`);
      removeBtn.innerHTML = `<svg width="10" height="10" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" aria-hidden="true"><path d="M4 4l8 8M12 4l-8 8"/></svg>`;
      removeBtn.addEventListener("click", () => stopWatchDir(w.directory));
      chip.appendChild(removeBtn);
      watchList.appendChild(chip);
    });

    if (state.watchers.length >= 2) {
      const stopAllBtn = document.createElement("button");
      stopAllBtn.type = "button";
      stopAllBtn.className = "btn btn-danger-ghost watch-stop-all";
      stopAllBtn.textContent = "Stop all";
      stopAllBtn.addEventListener("click", () => stopWatchDir(null));
      watchList.appendChild(stopAllBtn);
    }
  } else {
    watchPill.hidden = true;
    watchPill.classList.remove("is-watching");
    watchList.hidden = true;
    watchList.innerHTML = "";
  }
  updateWatchButtonForInput();
}

async function stopWatchDir(directory) {
  try {
    const url = directory
      ? `/api/watch?directory=${encodeURIComponent(directory)}`
      : "/api/watch";
    const res = await fetch(url, { method: "DELETE" });
    if (!res.ok) {
      const errData = await res.json().catch(() => ({}));
      throw new Error(errData.error || `HTTP ${res.status}`);
    }
    showIngestFeedback(
      directory
        ? `<span>Stopped watching <strong>${escapeHtml(directory)}</strong>.</span>`
        : "<span>Stopped all live watchers.</span>"
    );
    await fetchHealth();
  } catch (err) {
    showIngestFeedback(`Watch stop failed: ${escapeHtml(err.message)}`, true);
  }
}

function showIngestFeedback(html, isError = false) {
  const box = el("ingest-feedback");
  box.hidden = false;
  box.classList.toggle("is-error", isError);
  box.innerHTML = html;
}

function setIngestProgress(percent, label, visible = true) {
  const box = el("ingest-progress");
  const track = el("ingest-progress-track");
  const fill = el("ingest-progress-fill");
  const text = el("ingest-progress-label");
  box.hidden = !visible;
  const pct = Math.max(0, Math.min(100, Math.round(percent)));
  track.setAttribute("aria-valuenow", String(pct));
  fill.style.width = `${pct}%`;
  if (label) text.textContent = label;
}

function phasePercent(phase, completed, total) {
  const weights = {
    walk: [5, 15],
    hash: [15, 30],
    prune: [30, 40],
    chunk: [40, 58],
    embed: [58, 86],
    store: [86, 98],
    done: [100, 100],
  };
  const [start, end] = weights[phase] || [10, 50];
  if (total > 0) {
    return start + (end - start) * Math.min(1, completed / total);
  }
  return start;
}

async function handleIngest(event) {
  event.preventDefault();
  const dir = el("ingest-dir-input").value.trim();
  if (!dir) {
    showIngestFeedback("Enter a local directory path to index.", true);
    return;
  }

  const btn = el("ingest-btn");
  btn.disabled = true;
  btn.textContent = "Indexing…";
  el("ingest-feedback").hidden = true;
  setIngestProgress(4, "Starting incremental scan…", true);

  let finalReport = null;
  let streamError = null;
  try {
    const res = await fetch("/api/ingest/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ directory: dir }),
    });
    if (!res.ok) {
      const errData = await res.json().catch(() => ({}));
      throw new Error(errData.error || `HTTP ${res.status}`);
    }

    await consumeSse(res, (eventName, rawData) => {
      let parsed;
      try {
        parsed = JSON.parse(rawData);
      } catch {
        return;
      }
      if (eventName === "progress") {
        setIngestProgress(
          phasePercent(parsed.phase, parsed.completed, parsed.total),
          parsed.message || parsed.phase,
          true
        );
      } else if (eventName === "done") {
        finalReport = parsed;
      } else if (eventName === "error") {
        streamError = parsed.message || "Ingestion error";
      }
    });

    if (streamError) throw new Error(streamError);
    if (!finalReport) throw new Error("Ingestion stream ended unexpectedly");

    setIngestProgress(100, `Complete in ${Number(finalReport.elapsed_ms).toFixed(1)} ms`, true);
    const errSuffix = finalReport.errors?.length
      ? ` · <span class="delta-prn">${finalReport.errors.length} warning(s)</span>`
      : "";
    showIngestFeedback(
      `<span>Indexed <strong>${escapeHtml(finalReport.directory)}</strong></span>` +
        `<span class="delta-add">+${finalReport.added} added</span>` +
        `<span class="delta-upd">~${finalReport.updated} updated</span>` +
        `<span>=${finalReport.skipped} skipped</span>` +
        `<span class="delta-prn">-${finalReport.pruned} pruned</span>` +
        `<span>${finalReport.chunks_created} chunks · ${finalReport.images_indexed} images · ${Number(finalReport.elapsed_ms).toFixed(1)} ms${errSuffix}</span>`
    );
    await fetchHealth();
    if (state.activeTab === "explorer") fetchExplorer();
    if (state.activeTab === "analytics") fetchAnalytics();
  } catch (err) {
    setIngestProgress(0, "", false);
    showIngestFeedback(`Ingest failed: ${escapeHtml(err.message)}`, true);
  } finally {
    btn.disabled = false;
    btn.textContent = "Index";
  }
}

async function handleWatchToggle() {
  const watchBtn = el("watch-btn");
  const dir = el("ingest-dir-input").value.trim();
  watchBtn.disabled = true;
  try {
    if (isInputWatched()) {
      await stopWatchDir(dir);
    } else {
      if (!dir) {
        showIngestFeedback("Enter a directory path before enabling Watch.", true);
        return;
      }
      const res = await fetch("/api/watch", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ directory: dir }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
      const init = data.initial_ingest;
      const watchedPath = init?.directory || dir;
      showIngestFeedback(
        `<span>Live watching <strong>${escapeHtml(watchedPath)}</strong></span>` +
          (init
            ? `<span class="delta-add">+${init.added}</span> <span class="delta-upd">~${init.updated}</span> <span>=${init.skipped}</span>`
            : "")
      );
      await fetchHealth();
    }
  } catch (err) {
    showIngestFeedback(`Watch toggle failed: ${escapeHtml(err.message)}`, true);
  } finally {
    watchBtn.disabled = false;
  }
}

async function handleClearIndex() {
  const btn = el("clear-btn");
  if (!state.clearArmed) {
    state.clearArmed = true;
    btn.textContent = "Confirm Clear";
    btn.classList.add("is-confirming");
    state.clearTimer = setTimeout(() => {
      state.clearArmed = false;
      btn.textContent = "Clear";
      btn.classList.remove("is-confirming");
    }, 3500);
    return;
  }

  clearTimeout(state.clearTimer);
  state.clearArmed = false;
  btn.textContent = "Clearing…";
  btn.classList.remove("is-confirming");
  btn.disabled = true;

  try {
    const res = await fetch("/api/index", { method: "DELETE" });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
    cancelSearch();
    closeContextModal();
    closeRagDrawer();
    showIngestFeedback("SQLite file index cleared and watcher stopped (saved threads preserved).");
    el("waterfall-card").hidden = true;
    el("results-meta").hidden = true;
    state.lastHits = [];
    renderEmpty("Index cleared", "Index a directory above to rebuild chunks, FTS5 tokens, and vector embeddings.");
    await fetchHealth();
    if (state.activeTab === "explorer") fetchExplorer();
    if (state.activeTab === "analytics") fetchAnalytics();
  } catch (err) {
    showIngestFeedback(`Clear failed: ${escapeHtml(err.message)}`, true);
  } finally {
    btn.disabled = false;
    btn.textContent = "Clear";
  }
}

/* ── Search ────────────────────────────────────────────────────────────── */
function currentSearchPayload() {
  const imagePath = el("image-query-input").value.trim();
  const extRaw = el("filter-extensions").value.trim();
  const prefixRaw = el("filter-prefix").value.trim();
  const maxPerFileRaw = el("filter-max-per-file").value;

  const payload = {
    query: el("search-input").value.trim(),
    modality: state.modality,
    top_k: state.topK,
    rerank: state.rerank,
    weights: { ...state.weights },
  };
  if (imagePath) payload.image_path = imagePath;
  if (prefixRaw) payload.path_prefix = prefixRaw;
  if (extRaw) {
    payload.extensions = extRaw
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean);
  }
  if (maxPerFileRaw) payload.max_per_file = Number(maxPerFileRaw);
  if (state.mmrLambda < 1.0) payload.mmr_lambda = state.mmrLambda;
  return payload;
}

function renderWaterfall(latency) {
  const card = el("waterfall-card");
  if (!latency) {
    card.hidden = true;
    return;
  }
  const embed = Number(latency.embed_ms || 0);
  const bm25 = Number(latency.bm25_ms || 0);
  const vector = Number(latency.vector_ms || 0);
  const rerank = Number(latency.rerank_ms || 0);
  const total = Number(latency.total_ms || 0);
  const sum = Math.max(embed + bm25 + vector + rerank, 0.01);

  el("wf-total-label").textContent = `${total.toFixed(2)} ms total`;
  el("wf-embed-ms").textContent = embed.toFixed(2);
  el("wf-bm25-ms").textContent = bm25.toFixed(2);
  el("wf-vector-ms").textContent = vector.toFixed(2);
  el("wf-rerank-ms").textContent = rerank.toFixed(2);

  el("wf-seg-embed").style.width = `${(embed / sum) * 100}%`;
  el("wf-seg-bm25").style.width = `${(bm25 / sum) * 100}%`;
  el("wf-seg-vector").style.width = `${(vector / sum) * 100}%`;
  el("wf-seg-rerank").style.width = `${(rerank / sum) * 100}%`;
  card.hidden = false;
}

function renderEmpty(title, message, showReset = false) {
  const actionHtml = showReset
    ? `<div class="empty-actions"><button id="empty-reset-filters-btn" class="btn btn-secondary" type="button">Reset Filters &amp; Retry</button></div>`
    : "";
  el("results-list").innerHTML = `
    <div class="empty-state">
      <h2>${escapeHtml(title)}</h2>
      <p>${escapeHtml(message)}</p>
      ${actionHtml}
    </div>
  `;
  const resetBtn = el("empty-reset-filters-btn");
  if (resetBtn) {
    resetBtn.addEventListener("click", () => {
      state.modality = "all";
      document.querySelectorAll("[data-modality]").forEach((b) => {
        b.classList.toggle("is-active", b.dataset.modality === "all");
      });
      el("weights-reset-btn").click();
      if (el("search-input").value.trim()) handleSearch();
    });
  }
}

function renderHits(hits, query, meta = null) {
  state.lastHits = hits || [];
  const list = el("results-list");
  const metaBar = el("results-meta");

  if (!hits || hits.length === 0) {
    metaBar.hidden = true;
    const hasFilter =
      state.modality !== "all" ||
      state.weights.bm25 !== 1.0 ||
      state.weights.dense !== 1.0 ||
      state.weights.clip !== 0.6 ||
      state.mmrLambda < 1.0 ||
      Boolean(el("filter-extensions").value.trim()) ||
      Boolean(el("filter-prefix").value.trim()) ||
      Boolean(el("filter-max-per-file").value) ||
      Boolean(el("image-query-input").value.trim());
    renderEmpty(
      "No matching passages",
      "Try broader keywords, clear scoped filters, or index additional directories.",
      hasFilter
    );
    return;
  }

  if (meta) {
    metaBar.hidden = false;
    el("results-count-label").textContent = `${hits.length} result(s) from ${meta.total_candidates} candidate(s)`;
    const flags = [];
    if (meta.reranked) flags.push("reranked");
    if (meta.diversity_applied) flags.push("MMR");
    if (meta.max_per_file) flags.push(`max/file=${meta.max_per_file}`);
    el("results-config-label").textContent =
      `k=${meta.rrf_k} · bm25=${meta.weights.bm25} dense=${meta.weights.dense} clip=${meta.weights.clip}` +
      (flags.length ? ` · ${flags.join(" · ")}` : "");
  }

  list.innerHTML = "";
  hits.forEach((hit, idx) => {
    const card = document.createElement("article");
    card.className = "result-card";
    card.id = `hit-card-${hit.chunk_id}`;
    card.dataset.chunkId = String(hit.chunk_id);

    const modClass = hit.modality === "image" ? "mod-image" : hit.modality === "pdf" ? "mod-pdf" : "";
    const pills = [];
    const bm25 = formatScore(hit.bm25_score, 2);
    const dense = formatScore(hit.dense_score, 3);
    const clip = formatScore(hit.clip_score, 3);
    const rrf = formatScore(hit.rrf_score, 4);
    const rerank = formatScore(hit.rerank_score, 4);

    if (bm25 !== null) pills.push(`<span class="score-pill score-bm25">BM25 <strong>${bm25}</strong></span>`);
    if (dense !== null) pills.push(`<span class="score-pill score-dense">Dense <strong>${dense}</strong></span>`);
    if (clip !== null) pills.push(`<span class="score-pill score-clip">CLIP <strong>${clip}</strong></span>`);
    if (rrf !== null) pills.push(`<span class="score-pill score-rrf">RRF <strong>${rrf}</strong></span>`);
    if (rerank !== null) pills.push(`<span class="score-pill score-rerank">Rerank <strong>${rerank}</strong></span>`);

    const thumbHtml =
      hit.modality === "image"
        ? `<button class="thumb-btn" type="button" data-preview-path="${escapeHtml(hit.file_path)}" data-preview-label="${escapeHtml(hit.citation_label)}" title="Click to preview image">
             <img src="/api/file?path=${encodeURIComponent(hit.file_path)}" alt="${escapeHtml(hit.citation_label)}" loading="lazy" />
           </button>`
        : "";

    const canExpand = hit.content && hit.content.length > hit.snippet.length + 10;

    card.innerHTML = `
      <div class="result-head">
        <div class="result-identity">
          <div class="result-path-row">
            <span class="rank-badge">#${idx + 1}</span>
            <span class="citation-label" title="${escapeHtml(hit.citation_label)}">${escapeHtml(hit.citation_label)}</span>
            <span class="modality-tag ${modClass}">${escapeHtml(hit.modality)}</span>
          </div>
          ${hit.heading_or_symbol ? `<div class="result-breadcrumb">${escapeHtml(hit.heading_or_symbol)}</div>` : ""}
          <div class="result-fullpath">${escapeHtml(hit.file_path)}</div>
        </div>
      </div>
      <div class="result-body">
        <pre class="snippet-block">${highlightQuery(hit.snippet, query)}</pre>
        ${thumbHtml}
      </div>
      <div class="score-row">
        <div class="score-pills">${pills.join("")}</div>
        <div class="card-actions">
          <button class="expand-btn context-btn" type="button" data-chunk-id="${hit.chunk_id}">Context</button>
          ${canExpand ? `<button class="expand-btn toggle-chunk-btn" type="button" data-expanded="false">Show full chunk</button>` : ""}
        </div>
      </div>
    `;

    const expandBtn = card.querySelector(".toggle-chunk-btn");
    if (expandBtn) {
      const pre = card.querySelector(".snippet-block");
      expandBtn.addEventListener("click", () => {
        const expanded = expandBtn.dataset.expanded === "true";
        pre.innerHTML = highlightQuery(expanded ? hit.snippet : hit.content, query);
        expandBtn.dataset.expanded = expanded ? "false" : "true";
        expandBtn.textContent = expanded ? "Show full chunk" : "Collapse chunk";
      });
    }

    const ctxBtn = card.querySelector(".context-btn");
    if (ctxBtn) {
      ctxBtn.addEventListener("click", () => openChunkContext(hit.chunk_id));
    }

    const previewBtn = card.querySelector(".thumb-btn");
    if (previewBtn) {
      previewBtn.addEventListener("click", () => {
        openLightbox(previewBtn.dataset.previewPath, previewBtn.dataset.previewLabel);
      });
    }

    list.appendChild(card);
  });
}

let searchRequest = 0;
function cancelSearch() {
  ++searchRequest;
  el("results-list").setAttribute("aria-busy", "false");
  el("search-btn").disabled = false;
  el("search-btn").textContent = "Search";
}

async function handleSearch(event) {
  if (event) event.preventDefault();
  switchTab("search");
  const payload = currentSearchPayload();
  const errBox = el("search-error");
  const list = el("results-list");
  errBox.hidden = true;

  if (!payload.query && !payload.image_path) {
    errBox.hidden = false;
    errBox.textContent = "Enter a search query or provide an indexed image path.";
    el("search-input").focus();
    return;
  }

  const request = ++searchRequest;
  const btn = el("search-btn");
  btn.disabled = true;
  btn.textContent = "Searching…";
  list.setAttribute("aria-busy", "true");
  try {
    const res = await fetch("/api/search", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
    if (request !== searchRequest) return;
    renderWaterfall(data.latency);
    renderHits(data.hits, payload.query, data);
  } catch (err) {
    if (request !== searchRequest) return;
    errBox.hidden = false;
    errBox.textContent = `Search error: ${err.message}`;
  } finally {
    if (request === searchRequest) cancelSearch();
  }
}

/* ── Chunk Context Modal ───────────────────────────────────────────────── */
function chunkRangeLabel(c) {
  if (c.page_number) return `p.${c.page_number}`;
  if (c.start_line && c.end_line) return `L${c.start_line}-L${c.end_line}`;
  return c.modality;
}

let contextRequest = 0;
async function openChunkContext(chunkId) {
  const request = ++contextRequest;
  lastFocusedBeforeModal = document.activeElement;
  const modal = el("context-modal");
  const body = el("context-modal-body");
  const title = el("context-modal-title");
  title.textContent = "Loading context…";
  body.innerHTML = "";
  modal.hidden = false;
  el("context-close-btn").focus();

  try {
    const res = await fetch(`/api/chunk/${encodeURIComponent(chunkId)}`);
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);

    if (request !== contextRequest) return;
    title.textContent = `${data.chunk.file_path} (${data.sibling_count} chunk(s))`;
    const sections = [
      ["Previous chunk", data.prev, false],
      ["Matched chunk", data.chunk, true],
      ["Next chunk", data.next, false],
    ].filter(([, c]) => Boolean(c));

    body.innerHTML = sections
      .map(
        ([label, c, isTarget]) => `
        <div class="context-chunk ${isTarget ? "is-target" : ""}">
          <div class="context-chunk-head">
            <span>${escapeHtml(label)}${c.heading_or_symbol ? ` · ${escapeHtml(c.heading_or_symbol)}` : ""}</span>
            <span>${escapeHtml(chunkRangeLabel(c))}</span>
          </div>
          <pre>${escapeHtml(c.content)}</pre>
        </div>`
      )
      .join("");
  } catch (err) {
    if (request !== contextRequest) return;
    title.textContent = "Context unavailable";
    body.innerHTML = `<div class="error-banner">${escapeHtml(err.message)}</div>`;
  }
}

function closeContextModal() {
  ++contextRequest;
  el("context-modal").hidden = true;
  if (lastFocusedBeforeModal && typeof lastFocusedBeforeModal.focus === "function") {
    lastFocusedBeforeModal.focus();
  }
  lastFocusedBeforeModal = null;
}

/* ── RAG Sessions & Streaming ──────────────────────────────────────────── */
function focusCitation(citeIndex) {
  const chunkId = state.citationToChunkId.get(Number(citeIndex));
  if (!chunkId) return;
  const card = el(`hit-card-${chunkId}`);
  if (!card) return;
  document.querySelectorAll(".result-card.is-cited-highlight").forEach((node) => {
    node.classList.remove("is-cited-highlight");
  });
  card.classList.add("is-cited-highlight");
  card.scrollIntoView({ behavior: "smooth", block: "center" });
  setTimeout(() => card.classList.remove("is-cited-highlight"), 2600);
}

function renderAnswerWithCitations(rawText) {
  const safe = escapeHtml(rawText);
  return safe
    .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
    .replace(/`([^`]+)`/g, '<code class="mono">$1</code>')
    .replace(/\[(\d+)\]/g, (full, num) => {
      if (!state.citationToChunkId.has(Number(num))) return full;
      return `<button type="button" class="citation-chip" data-cite-index="${num}" title="Highlight source [${num}]">[${num}]</button>`;
    });
}

function updateSessionButtons() {
  const hasSession = Boolean(state.activeSessionId);
  el("export-session-btn").disabled = !hasSession;
  el("delete-session-btn").disabled = !hasSession;
}

async function fetchSessions() {
  try {
    const res = await fetch("/api/sessions");
    if (!res.ok) return;
    const data = await res.json();
    const sel = el("session-select");
    const current = state.activeSessionId ? String(state.activeSessionId) : "";
    sel.innerHTML = `<option value="">New thread</option>`;
    (data.sessions || []).forEach((s) => {
      const opt = document.createElement("option");
      opt.value = String(s.id);
      opt.textContent = `${s.title} (${s.message_count})`;
      sel.appendChild(opt);
    });
    sel.value = current;
    updateSessionButtons();
  } catch {
    // Non-fatal
  }
}

async function loadSession(sessionId) {
  const historyBox = el("rag-history");
  if (!sessionId) {
    state.activeSessionId = null;
    historyBox.hidden = true;
    historyBox.innerHTML = "";
    el("rag-answer").textContent = "";
    el("rag-query-display").textContent = "";
    el("rag-citations-section").hidden = true;
    el("rag-prompt-details").hidden = true;
    updateSessionButtons();
    return;
  }

  try {
    const res = await fetch(`/api/sessions/${encodeURIComponent(sessionId)}`);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    state.activeSessionId = data.session.id;
    updateSessionButtons();
    openRagDrawer();

    const msgs = data.messages || [];
    if (msgs.length === 0) {
      historyBox.hidden = true;
      historyBox.innerHTML = "";
    } else {
      historyBox.hidden = false;
      historyBox.innerHTML = msgs
        .map((m) => {
          const isUser = m.role === "user";
          const roleLabel = isUser ? "You" : `Kestrel${m.mode ? ` · ${m.mode}` : ""}`;
          return `<div class="history-turn ${isUser ? "is-user" : "is-assistant"}">
            <span class="history-role">${escapeHtml(roleLabel)}</span>
            ${escapeHtml(m.content)}
          </div>`;
        })
        .join("");
    }
    el("rag-query-display").textContent = `Continuing thread: ${data.session.title}`;
    el("rag-answer").textContent = "";
    el("rag-citations-section").hidden = true;
    el("rag-prompt-details").hidden = true;
  } catch (err) {
    el("rag-error").hidden = false;
    el("rag-error").textContent = `Failed loading thread: ${err.message}`;
  }
}

function openRagDrawer() {
  el("rag-drawer").hidden = false;
  el("workspace").classList.add("has-rag-open");
  fetchSessions();
}

function closeRagDrawer() {
  if (state.ragAbort) {
    state.ragAbort.abort();
    state.ragAbort = null;
  }
  el("rag-drawer").hidden = true;
  el("workspace").classList.remove("has-rag-open");
}

async function handleAsk() {
  switchTab("search");
  const payload = currentSearchPayload();
  if (!payload.query) {
    const errBox = el("search-error");
    errBox.hidden = false;
    errBox.textContent = "Enter a question to run grounded RAG synthesis.";
    el("search-input").focus();
    return;
  }
  if (state.activeSessionId) {
    payload.session_id = state.activeSessionId;
  }

  el("search-error").hidden = true;
  cancelSearch();
  openRagDrawer();

  if (state.ragAbort) state.ragAbort.abort();
  const controller = new AbortController();
  state.ragAbort = controller;

  const answerEl = el("rag-answer");
  const modeBadge = el("rag-mode-badge");
  const errorEl = el("rag-error");
  const citationsSection = el("rag-citations-section");
  const citationsList = el("rag-citations-list");
  const promptDetails = el("rag-prompt-details");
  const promptPre = el("rag-prompt-pre");

  el("rag-query-display").textContent = `“${payload.query}”`;
  errorEl.hidden = true;
  citationsSection.hidden = true;
  citationsList.innerHTML = "";
  promptDetails.hidden = true;
  promptPre.textContent = "";
  state.citationToChunkId = new Map();
  let accumulated = "";
  answerEl.textContent = "";
  answerEl.classList.add("is-streaming");
  modeBadge.textContent = "Retrieving…";
  modeBadge.classList.remove("is-llm");

  const askBtn = el("ask-btn");
  askBtn.disabled = true;

  try {
    const res = await fetch("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      signal: controller.signal,
    });
    if (!res.ok) {
      const errData = await res.json().catch(() => ({}));
      throw new Error(errData.error || `HTTP ${res.status}`);
    }

    await consumeSse(res, (eventName, rawData) => {
      if (controller.signal.aborted || !rawData) return;
      let parsed;
      try {
        parsed = JSON.parse(rawData);
      } catch {
        return;
      }

      if (eventName === "retrieval") {
        if (parsed.session_id) {
          state.activeSessionId = parsed.session_id;
          updateSessionButtons();
        }
        const isLlm = parsed.mode === "llm";
        modeBadge.textContent = isLlm ? `LLM · ${parsed.model}` : "Extractive · Offline";
        modeBadge.classList.toggle("is-llm", isLlm);
        renderWaterfall(parsed.latency);
        if (Array.isArray(parsed.hits)) {
          renderHits(parsed.hits, payload.query, {
            rrf_k: 60,
            weights: payload.weights,
            reranked: parsed.reranked,
            diversity_applied: parsed.diversity_applied,
            max_per_file: payload.max_per_file || null,
            total_candidates: parsed.total_candidates,
          });
        }
        if (Array.isArray(parsed.citations) && parsed.citations.length > 0) {
          citationsSection.hidden = false;
          citationsList.innerHTML = "";
          parsed.citations.forEach((cite) => {
            state.citationToChunkId.set(Number(cite.index), cite.chunk_id);
            const item = document.createElement("button");
            item.type = "button";
            item.className = "citation-list-item";
            item.innerHTML = `<span><strong style="color:var(--accent-amber)">[${cite.index}]</strong> ${escapeHtml(cite.label)}</span><span style="color:var(--text-muted)">${escapeHtml(cite.modality)}</span>`;
            item.addEventListener("click", () => focusCitation(cite.index));
            citationsList.appendChild(item);
          });
        }
      } else if (eventName === "prompt") {
        promptDetails.hidden = false;
        promptPre.textContent = `SYSTEM:\n${parsed.system || ""}\n\nUSER:\n${parsed.user || ""}`;
      } else if (eventName === "token") {
        accumulated += parsed.text || "";
        answerEl.innerHTML = renderAnswerWithCitations(accumulated);
      } else if (eventName === "error") {
        errorEl.hidden = false;
        errorEl.textContent = parsed.message || "Streaming error occurred.";
      } else if (eventName === "done") {
        answerEl.classList.remove("is-streaming");
        fetchSessions();
      }
    });
  } catch (err) {
    if (!controller.signal.aborted && err.name !== "AbortError") {
      errorEl.hidden = false;
      errorEl.textContent = `Ask failed: ${err.message}`;
    }
  } finally {
    if (state.ragAbort === controller || !state.ragAbort) {
      answerEl.classList.remove("is-streaming");
      askBtn.disabled = false;
      state.ragAbort = null;
    }
  }
}

/* ── Corpus Explorer ───────────────────────────────────────────────────── */
async function fetchExplorer() {
  const params = new URLSearchParams();
  const mod = el("exp-modality").value;
  const ext = el("exp-ext").value.trim();
  const prefix = el("exp-prefix").value.trim();
  if (mod && mod !== "all") params.set("modality", mod);
  if (ext) params.set("ext", ext);
  if (prefix) params.set("prefix", prefix);
  params.set("limit", "200");

  const tbody = el("explorer-tbody");
  const meta = el("explorer-meta");
  try {
    const res = await fetch(`/api/files?${params.toString()}`);
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
    meta.textContent = `Showing ${(data.files || []).length} of ${data.total} indexed file(s)`;

    if (!data.files || data.files.length === 0) {
      tbody.innerHTML = `<tr><td colspan="7" style="text-align:center;color:var(--text-muted);padding:24px;">No indexed files match these filters.</td></tr>`;
      return;
    }

    tbody.innerHTML = "";
    data.files.forEach((f) => {
      const tr = document.createElement("tr");
      const extLabel = f.extension ? `.${f.extension}` : "—";
      tr.innerHTML = `
        <td class="cell-path">${escapeHtml(f.path)}</td>
        <td><span class="modality-tag">${escapeHtml(f.modality)}</span></td>
        <td class="mono">${escapeHtml(extLabel)}</td>
        <td class="num">${f.chunk_count}</td>
        <td class="num">${formatBytes(f.size_bytes)}</td>
        <td class="mono" style="color:var(--text-muted)">${escapeHtml(f.sha256_short)}</td>
        <td><button class="expand-btn" type="button">Scope search</button></td>
      `;
      tr.querySelector("button").addEventListener("click", () => {
        el("filter-prefix").value = f.path;
        el("weights-drawer").hidden = false;
        el("weights-toggle-btn").setAttribute("aria-expanded", "true");
        el("weights-toggle-btn").textContent = "Weights & Filters ▴";
        switchTab("search");
        el("search-input").focus();
      });
      tbody.appendChild(tr);
    });
  } catch (err) {
    meta.textContent = `Explorer error: ${err.message}`;
  }
}

/* ── Analytics ─────────────────────────────────────────────────────────── */
function renderBarList(containerId, items, isMod = false) {
  const box = el(containerId);
  if (!items || items.length === 0) {
    box.innerHTML = `<span style="color:var(--text-muted);font-size:0.8rem;">No indexed data yet.</span>`;
    return;
  }
  const maxChunks = Math.max(...items.map((i) => i.chunk_count), 1);
  box.innerHTML = items
    .map(
      (i) => `
      <div class="bar-row">
        <span class="mono">${escapeHtml(i.key)}</span>
        <div class="bar-track"><div class="bar-fill ${isMod ? "is-mod" : ""}" style="width:${(i.chunk_count / maxChunks) * 100}%"></div></div>
        <span class="bar-meta">${i.chunk_count} chunk${i.chunk_count === 1 ? "" : "s"}</span>
      </div>`
    )
    .join("");
}

async function fetchAnalytics() {
  try {
    const res = await fetch("/api/analytics");
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);

    el("an-queries").textContent = String(data.total_queries ?? 0);
    el("an-zero-hits").textContent = String(data.zero_hit_queries ?? 0);
    el("an-p50").textContent = `${Number(data.p50_ms || 0).toFixed(2)} ms`;
    el("an-p95").textContent = `${Number(data.p95_ms || 0).toFixed(2)} ms`;

    renderBarList("an-by-modality", data.by_modality || [], true);
    renderBarList("an-by-extension", data.by_extension || [], false);

    const tbody = el("an-recent-tbody");
    const recent = data.recent_queries || [];
    if (recent.length === 0) {
      tbody.innerHTML = `<tr><td colspan="5" style="text-align:center;color:var(--text-muted);padding:20px;">No searches logged yet.</td></tr>`;
      return;
    }
    tbody.innerHTML = "";
    recent.forEach((q) => {
      const tr = document.createElement("tr");
      tr.className = "is-clickable";
      tr.innerHTML = `
        <td class="cell-path">${escapeHtml(q.query)}</td>
        <td><span class="modality-tag">${escapeHtml(q.modality)}</span></td>
        <td class="num">${q.hit_count}</td>
        <td class="num">${Number(q.total_ms).toFixed(2)} ms</td>
        <td class="mono">${q.reranked ? "yes" : "no"}</td>
      `;
      tr.addEventListener("click", () => {
        el("search-input").value = q.query;
        handleSearch();
      });
      tbody.appendChild(tr);
    });
  } catch {
    // Non-fatal
  }
}

/* ── Lightbox ──────────────────────────────────────────────────────────── */
function openLightbox(filePath, label) {
  lastFocusedBeforeModal = document.activeElement;
  el("lightbox-img").src = `/api/file?path=${encodeURIComponent(filePath)}`;
  el("lightbox-img").alt = label || filePath;
  el("lightbox-caption").textContent = label || filePath;
  el("lightbox").hidden = false;
  el("lightbox-close-btn").focus();
}

function closeLightbox() {
  el("lightbox").hidden = true;
  el("lightbox-img").src = "";
  if (lastFocusedBeforeModal && typeof lastFocusedBeforeModal.focus === "function") {
    lastFocusedBeforeModal.focus();
  }
  lastFocusedBeforeModal = null;
}

/* ── Saved Search Presets ──────────────────────────────────────────────── */
function setPresetStatus(msg) {
  const s = el("preset-status");
  if (s) s.textContent = msg || "";
}

function currentPresetConfig() {
  return {
    modality: state.modality,
    rerank: state.rerank,
    weights: { ...state.weights },
    topK: state.topK,
    mmrLambda: state.mmrLambda,
    maxPerFile: el("filter-max-per-file").value || "",
    extensions: el("filter-extensions").value.trim(),
    path_prefix: el("filter-prefix").value.trim(),
  };
}

function applyPresetConfig(cfg) {
  if (!cfg || typeof cfg !== "object") return;
  if (cfg.modality) {
    state.modality = cfg.modality;
    document.querySelectorAll("[data-modality]").forEach((b) => {
      b.classList.toggle("is-active", b.dataset.modality === cfg.modality);
    });
  }
  if (typeof cfg.rerank === "boolean") {
    state.rerank = cfg.rerank;
    el("rerank-toggle").checked = cfg.rerank;
  }
  if (cfg.weights && typeof cfg.weights === "object") {
    const bm25 = Number.isFinite(Number(cfg.weights.bm25)) ? Number(cfg.weights.bm25) : 1.0;
    const dense = Number.isFinite(Number(cfg.weights.dense)) ? Number(cfg.weights.dense) : 1.0;
    const clip = Number.isFinite(Number(cfg.weights.clip)) ? Number(cfg.weights.clip) : 0.6;
    state.weights = { bm25, dense, clip };
    el("weight-bm25").value = String(bm25);
    el("weight-bm25-val").textContent = bm25.toFixed(2);
    el("weight-dense").value = String(dense);
    el("weight-dense-val").textContent = dense.toFixed(2);
    el("weight-clip").value = String(clip);
    el("weight-clip-val").textContent = clip.toFixed(2);
  }
  if (Number.isFinite(Number(cfg.topK))) {
    state.topK = Number(cfg.topK);
    el("top-k-range").value = String(state.topK);
    el("top-k-val").textContent = String(state.topK);
  }
  if (Number.isFinite(Number(cfg.mmrLambda))) {
    state.mmrLambda = Number(cfg.mmrLambda);
    el("mmr-range").value = String(state.mmrLambda);
    el("mmr-val").textContent = state.mmrLambda >= 1.0 ? "Off" : state.mmrLambda.toFixed(1);
  }
  if (typeof cfg.extensions === "string") el("filter-extensions").value = cfg.extensions;
  if (typeof cfg.path_prefix === "string") el("filter-prefix").value = cfg.path_prefix;
  if (cfg.maxPerFile !== undefined) el("filter-max-per-file").value = String(cfg.maxPerFile || "");
}

async function fetchPresets(selectedId = null) {
  try {
    const res = await fetch("/api/presets");
    if (!res.ok) return;
    const data = await res.json();
    state.presets = Array.isArray(data.presets) ? data.presets : [];
    const sel = el("preset-select");
    const keepId = selectedId !== null ? String(selectedId) : sel.value;
    sel.innerHTML = `<option value="">Saved presets…</option>`;
    state.presets.forEach((p) => {
      const opt = document.createElement("option");
      opt.value = String(p.id);
      opt.textContent = p.name;
      sel.appendChild(opt);
    });
    sel.value = state.presets.some((p) => String(p.id) === keepId) ? keepId : "";
    el("preset-delete-btn").disabled = !sel.value;
  } catch {
    // Non-fatal
  }
}

async function handleSavePreset() {
  const name = el("preset-name-input").value.trim();
  if (!name) {
    setPresetStatus("Enter a name first.");
    el("preset-name-input").focus();
    return;
  }
  const btn = el("preset-save-btn");
  btn.disabled = true;
  try {
    const res = await fetch("/api/presets", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name, config: currentPresetConfig() }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
    el("preset-name-input").value = "";
    await fetchPresets(data.id);
    setPresetStatus(`Saved "${data.name}"`);
  } catch (err) {
    setPresetStatus(`Save failed: ${err.message}`);
  } finally {
    btn.disabled = false;
  }
}

async function handleDeletePreset() {
  const id = el("preset-select").value;
  if (!id) return;
  const btn = el("preset-delete-btn");
  btn.disabled = true;
  try {
    const res = await fetch(`/api/presets/${encodeURIComponent(id)}`, { method: "DELETE" });
    if (!res.ok) {
      const data = await res.json().catch(() => ({}));
      throw new Error(data.error || `HTTP ${res.status}`);
    }
    await fetchPresets("");
    setPresetStatus("Preset deleted.");
  } catch (err) {
    setPresetStatus(`Delete failed: ${err.message}`);
    btn.disabled = false;
  }
}

/* ── Event Wiring ──────────────────────────────────────────────────────── */
function wireEvents() {
  el("auth-form").addEventListener("submit", handleAuthLogin);
  el("lock-btn").addEventListener("click", handleAuthLogout);

  el("ingest-form").addEventListener("submit", handleIngest);
  el("ingest-dir-input").addEventListener("input", updateWatchButtonForInput);
  el("watch-btn").addEventListener("click", handleWatchToggle);
  el("clear-btn").addEventListener("click", handleClearIndex);

  el("preset-save-btn").addEventListener("click", handleSavePreset);
  el("preset-delete-btn").addEventListener("click", handleDeletePreset);
  el("preset-select").addEventListener("change", (ev) => {
    const id = ev.target.value;
    el("preset-delete-btn").disabled = !id;
    if (!id) {
      setPresetStatus("");
      return;
    }
    const preset = state.presets.find((p) => String(p.id) === id);
    if (!preset) return;
    applyPresetConfig(preset.config);
    setPresetStatus(`Applied "${preset.name}"`);
    if (el("search-input").value.trim() || el("image-query-input").value.trim()) {
      handleSearch();
    }
  });

  el("tab-search").addEventListener("click", () => switchTab("search"));
  el("tab-explorer").addEventListener("click", () => switchTab("explorer"));
  el("tab-analytics").addEventListener("click", () => switchTab("analytics"));

  el("exp-refresh-btn").addEventListener("click", fetchExplorer);
  el("exp-modality").addEventListener("change", fetchExplorer);

  el("search-form").addEventListener("submit", handleSearch);
  el("ask-btn").addEventListener("click", handleAsk);
  el("rag-close-btn").addEventListener("click", closeRagDrawer);

  el("session-select").addEventListener("change", (ev) => {
    const val = ev.target.value;
    loadSession(val ? Number(val) : null);
  });
  el("new-session-btn").addEventListener("click", () => loadSession(null));
  el("export-session-btn").addEventListener("click", () => {
    if (!state.activeSessionId) return;
    window.location.href = `/api/sessions/${encodeURIComponent(state.activeSessionId)}/export`;
  });
  el("delete-session-btn").addEventListener("click", async () => {
    if (!state.activeSessionId) return;
    const res = await fetch(`/api/sessions/${encodeURIComponent(state.activeSessionId)}`, {
      method: "DELETE",
    });
    if (res.ok) {
      await loadSession(null);
      await fetchSessions();
    }
  });

  el("rag-answer").addEventListener("click", (ev) => {
    const chip = ev.target.closest("[data-cite-index]");
    if (chip) focusCitation(chip.dataset.citeIndex);
  });

  document.querySelectorAll("[data-modality]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.modality = btn.dataset.modality;
      document.querySelectorAll("[data-modality]").forEach((b) => {
        b.classList.toggle("is-active", b === btn);
      });
      if (el("search-input").value.trim() || el("image-query-input").value.trim()) {
        handleSearch();
      }
    });
  });

  el("rerank-toggle").addEventListener("change", (ev) => {
    state.rerank = ev.target.checked;
  });

  el("weights-toggle-btn").addEventListener("click", () => {
    const drawer = el("weights-drawer");
    const opening = drawer.hidden;
    drawer.hidden = !opening;
    el("weights-toggle-btn").setAttribute("aria-expanded", String(opening));
    el("weights-toggle-btn").textContent = opening ? "Weights & Filters ▴" : "Weights & Filters ▾";
  });

  const bindSlider = (id, valId, cb, digits = 2) => {
    const input = el(id);
    const val = el(valId);
    input.addEventListener("input", () => {
      const n = Number(input.value);
      val.textContent = digits === 0 ? String(n) : n.toFixed(digits);
      cb(n);
    });
  };

  bindSlider("weight-bm25", "weight-bm25-val", (n) => { state.weights.bm25 = n; });
  bindSlider("weight-dense", "weight-dense-val", (n) => { state.weights.dense = n; });
  bindSlider("weight-clip", "weight-clip-val", (n) => { state.weights.clip = n; });
  bindSlider("top-k-range", "top-k-val", (n) => { state.topK = n; }, 0);

  el("mmr-range").addEventListener("input", () => {
    const n = Number(el("mmr-range").value);
    state.mmrLambda = n;
    el("mmr-val").textContent = n >= 1.0 ? "Off" : n.toFixed(1);
  });

  el("weights-reset-btn").addEventListener("click", () => {
    state.weights = { bm25: 1.0, dense: 1.0, clip: 0.6 };
    state.topK = 8;
    state.mmrLambda = 1.0;
    el("weight-bm25").value = "1.0";
    el("weight-bm25-val").textContent = "1.00";
    el("weight-dense").value = "1.0";
    el("weight-dense-val").textContent = "1.00";
    el("weight-clip").value = "0.6";
    el("weight-clip-val").textContent = "0.60";
    el("top-k-range").value = "8";
    el("top-k-val").textContent = "8";
    el("mmr-range").value = "1.0";
    el("mmr-val").textContent = "Off";
    el("filter-extensions").value = "";
    el("filter-prefix").value = "";
    el("filter-max-per-file").value = "";
    el("image-query-input").value = "";
    el("preset-select").value = "";
    el("preset-delete-btn").disabled = true;
    setPresetStatus("");
  });

  el("context-close-btn").addEventListener("click", closeContextModal);
  el("context-modal").addEventListener("click", (ev) => {
    if (ev.target === el("context-modal")) closeContextModal();
  });

  el("lightbox-close-btn").addEventListener("click", closeLightbox);
  el("lightbox").addEventListener("click", (ev) => {
    if (ev.target === el("lightbox")) closeLightbox();
  });

  document.addEventListener("keydown", (ev) => {
    if (!el("auth-modal").hidden) {
      return;
    }
    if (ev.key === "Escape") {
      if (!el("context-modal").hidden) {
        closeContextModal();
      } else if (!el("lightbox").hidden) {
        closeLightbox();
      } else if (!el("rag-drawer").hidden) {
        closeRagDrawer();
        el("ask-btn").focus();
      }
      return;
    }
    const tag = document.activeElement?.tagName;
    if (ev.key === "/" && tag !== "INPUT" && tag !== "TEXTAREA" && tag !== "SELECT") {
      ev.preventDefault();
      switchTab("search");
      el("search-input").focus();
      return;
    }
    if ((ev.metaKey || ev.ctrlKey) && ev.key === "Enter" && document.activeElement === el("search-input")) {
      ev.preventDefault();
      handleAsk();
    }
  });
}

wireEvents();
fetchHealth().then((ok) => {
  if (ok) fetchPresets();
});
setInterval(fetchHealth, 10000);

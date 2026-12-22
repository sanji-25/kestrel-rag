const state = {
  modality: "all",
  rerank: true,
  weights: { bm25: 1.0, dense: 1.0, clip: 0.6 },
  topK: 8,
  watching: false,
  watchedDir: null,
  clearArmed: false,
  clearTimer: null,
  lastHits: [],
  citationToChunkId: new Map(),
  ragAbort: null,
};

const el = (id) => document.getElementById(id);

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

async function fetchHealth() {
  const pill = el("health-pill");
  const label = el("health-label");
  try {
    const res = await fetch("/api/health");
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();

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
    state.watching = Boolean(watch.active);
    state.watchedDir = watch.directory || null;
    updateWatchUi();

    const dirInput = el("ingest-dir-input");
    if (!dirInput.value && data.index?.roots?.length > 0) {
      dirInput.value = data.index.roots[0];
    }
  } catch (err) {
    pill.classList.remove("is-healthy");
    pill.classList.add("is-error");
    label.textContent = "Offline";
    pill.title = String(err);
  }
}

function updateWatchUi() {
  const watchPill = el("watch-pill");
  const watchLabel = el("watch-label");
  const watchBtn = el("watch-btn");
  if (state.watching) {
    watchPill.hidden = false;
    watchPill.classList.add("is-watching");
    const folder = state.watchedDir ? state.watchedDir.split("/").pop() : "active";
    watchLabel.textContent = `Watching · ${folder}`;
    watchBtn.textContent = "Stop Watch";
    watchBtn.classList.add("is-active");
    watchBtn.setAttribute("aria-pressed", "true");
  } else {
    watchPill.hidden = true;
    watchPill.classList.remove("is-watching");
    watchBtn.textContent = "Watch";
    watchBtn.classList.remove("is-active");
    watchBtn.setAttribute("aria-pressed", "false");
  }
}

function showIngestFeedback(html, isError = false) {
  const box = el("ingest-feedback");
  box.hidden = false;
  box.classList.toggle("is-error", isError);
  box.innerHTML = html;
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
  try {
    const res = await fetch("/api/ingest", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ directory: dir }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);

    const errSuffix = data.errors?.length
      ? ` · <span class="delta-prn">${data.errors.length} warning(s)</span>`
      : "";
    showIngestFeedback(
      `<span>Indexed <strong>${escapeHtml(data.directory)}</strong></span>` +
        `<span class="delta-add">+${data.added} added</span>` +
        `<span class="delta-upd">~${data.updated} updated</span>` +
        `<span>=${data.skipped} skipped</span>` +
        `<span class="delta-prn">-${data.pruned} pruned</span>` +
        `<span>${data.chunks_created} chunks · ${data.images_indexed} images · ${Number(data.elapsed_ms).toFixed(1)} ms${errSuffix}</span>`
    );
    await fetchHealth();
  } catch (err) {
    showIngestFeedback(`Ingest failed: ${escapeHtml(err.message)}`, true);
  } finally {
    btn.disabled = false;
    btn.textContent = "Index";
  }
}

async function handleWatchToggle() {
  const watchBtn = el("watch-btn");
  watchBtn.disabled = true;
  try {
    if (state.watching) {
      const res = await fetch("/api/watch", { method: "DELETE" });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      showIngestFeedback("Live watcher stopped.");
    } else {
      const dir = el("ingest-dir-input").value.trim();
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
      showIngestFeedback(
        `<span>Live watching <strong>${escapeHtml(data.directory)}</strong></span>` +
          (init
            ? `<span class="delta-add">+${init.added}</span> <span class="delta-upd">~${init.updated}</span> <span>=${init.skipped}</span>`
            : "")
      );
    }
    await fetchHealth();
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
    showIngestFeedback("SQLite index cleared and watcher stopped.");
    el("waterfall-card").hidden = true;
    el("results-meta").hidden = true;
    state.lastHits = [];
    renderEmpty("Index cleared", "Index a directory above to rebuild chunks, FTS5 tokens, and vector embeddings.");
    await fetchHealth();
  } catch (err) {
    showIngestFeedback(`Clear failed: ${escapeHtml(err.message)}`, true);
  } finally {
    btn.disabled = false;
    btn.textContent = "Clear";
  }
}

function currentSearchPayload() {
  const imagePath = el("image-query-input").value.trim();
  const payload = {
    query: el("search-input").value.trim(),
    modality: state.modality,
    top_k: state.topK,
    rerank: state.rerank,
    weights: { ...state.weights },
  };
  if (imagePath) payload.image_path = imagePath;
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
      if (el("search-input").value.trim()) {
        handleSearch();
      }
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
      Boolean(el("image-query-input").value.trim());
    renderEmpty(
      "No matching passages",
      "Try broader keywords, switch modality to All, or index additional directories.",
      hasFilter
    );
    return;
  }

  if (meta) {
    metaBar.hidden = false;
    el("results-count-label").textContent = `${hits.length} result(s) from ${meta.total_candidates} candidate(s)`;
    el("results-config-label").textContent =
      `k=${meta.rrf_k} · bm25=${meta.weights.bm25} dense=${meta.weights.dense} clip=${meta.weights.clip}` +
      (meta.reranked ? " · reranked" : "");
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
        ${canExpand ? `<button class="expand-btn" type="button" data-expanded="false">Show full chunk</button>` : ""}
      </div>
    `;

    const expandBtn = card.querySelector(".expand-btn");
    if (expandBtn) {
      const pre = card.querySelector(".snippet-block");
      expandBtn.addEventListener("click", () => {
        const expanded = expandBtn.dataset.expanded === "true";
        pre.innerHTML = highlightQuery(expanded ? hit.snippet : hit.content, query);
        expandBtn.dataset.expanded = expanded ? "false" : "true";
        expandBtn.textContent = expanded ? "Show full chunk" : "Collapse chunk";
      });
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

async function handleSearch(event) {
  if (event) event.preventDefault();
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
    renderWaterfall(data.latency);
    renderHits(data.hits, payload.query, data);
  } catch (err) {
    errBox.hidden = false;
    errBox.textContent = `Search error: ${err.message}`;
  } finally {
    list.setAttribute("aria-busy", "false");
    btn.disabled = false;
    btn.textContent = "Search";
  }
}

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

function openRagDrawer() {
  el("rag-drawer").hidden = false;
  el("workspace").classList.add("has-rag-open");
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
  const payload = currentSearchPayload();
  if (!payload.query) {
    const errBox = el("search-error");
    errBox.hidden = false;
    errBox.textContent = "Enter a question to run grounded RAG synthesis.";
    return;
  }

  el("search-error").hidden = true;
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

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    const handleEvent = (eventName, rawData) => {
      if (!rawData) return;
      let parsed;
      try {
        parsed = JSON.parse(rawData);
      } catch {
        return;
      }

      if (eventName === "retrieval") {
        const isLlm = parsed.mode === "llm";
        modeBadge.textContent = isLlm ? `LLM · ${parsed.model}` : "Extractive · Offline";
        modeBadge.classList.toggle("is-llm", isLlm);
        renderWaterfall(parsed.latency);
        if (Array.isArray(parsed.hits)) {
          renderHits(parsed.hits, payload.query, {
            rrf_k: 60,
            weights: payload.weights,
            reranked: parsed.reranked,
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
      }
    };

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      let boundary;
      while ((boundary = buffer.indexOf("\n\n")) !== -1) {
        const block = buffer.slice(0, boundary);
        buffer = buffer.slice(boundary + 2);
        let eventName = "message";
        const dataLines = [];
        for (const line of block.split("\n")) {
          if (line.startsWith("event:")) {
            eventName = line.slice(6).trim();
          } else if (line.startsWith("data:")) {
            dataLines.push(line.slice(5).trim());
          }
        }
        handleEvent(eventName, dataLines.join("\n"));
      }
    }
  } catch (err) {
    if (err.name !== "AbortError") {
      errorEl.hidden = false;
      errorEl.textContent = `Ask failed: ${err.message}`;
    }
  } finally {
    answerEl.classList.remove("is-streaming");
    askBtn.disabled = false;
    if (state.ragAbort === controller) state.ragAbort = null;
  }
}

let lastFocusedBeforeLightbox = null;

function openLightbox(filePath, label) {
  lastFocusedBeforeLightbox = document.activeElement;
  el("lightbox-img").src = `/api/file?path=${encodeURIComponent(filePath)}`;
  el("lightbox-img").alt = label || filePath;
  el("lightbox-caption").textContent = label || filePath;
  el("lightbox").hidden = false;
  el("lightbox-close-btn").focus();
}

function closeLightbox() {
  el("lightbox").hidden = true;
  el("lightbox-img").src = "";
  if (lastFocusedBeforeLightbox && typeof lastFocusedBeforeLightbox.focus === "function") {
    lastFocusedBeforeLightbox.focus();
  }
  lastFocusedBeforeLightbox = null;
}

function wireEvents() {
  el("ingest-form").addEventListener("submit", handleIngest);
  el("watch-btn").addEventListener("click", handleWatchToggle);
  el("clear-btn").addEventListener("click", handleClearIndex);

  el("search-form").addEventListener("submit", handleSearch);
  el("ask-btn").addEventListener("click", handleAsk);
  el("rag-close-btn").addEventListener("click", closeRagDrawer);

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
    el("weights-toggle-btn").textContent = opening ? "Hybrid Weights ▴" : "Hybrid Weights ▾";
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

  el("weights-reset-btn").addEventListener("click", () => {
    state.weights = { bm25: 1.0, dense: 1.0, clip: 0.6 };
    state.topK = 8;
    el("weight-bm25").value = "1.0";
    el("weight-bm25-val").textContent = "1.00";
    el("weight-dense").value = "1.0";
    el("weight-dense-val").textContent = "1.00";
    el("weight-clip").value = "0.6";
    el("weight-clip-val").textContent = "0.60";
    el("top-k-range").value = "8";
    el("top-k-val").textContent = "8";
    el("image-query-input").value = "";
  });

  el("lightbox-close-btn").addEventListener("click", closeLightbox);
  el("lightbox").addEventListener("click", (ev) => {
    if (ev.target === el("lightbox")) closeLightbox();
  });

  document.addEventListener("keydown", (ev) => {
    if (ev.key === "Escape") {
      if (!el("lightbox").hidden) {
        closeLightbox();
      } else if (!el("rag-drawer").hidden) {
        closeRagDrawer();
        el("ask-btn").focus();
      }
      return;
    }
    const tag = document.activeElement?.tagName;
    if (ev.key === "/" && tag !== "INPUT" && tag !== "TEXTAREA") {
      ev.preventDefault();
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
fetchHealth();
setInterval(fetchHealth, 10000);

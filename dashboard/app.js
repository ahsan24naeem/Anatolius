/* Antinous Interactive Dashboard (plain JS + Chart.js v4) */

const state = {
  metrics: null,
  charts: {
    asr: null,
    cost: null,
    ga: null,
  },
  pollTimer: null,
};

function escHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function pct(val) {
  if (val === null || val === undefined || Number.isNaN(Number(val))) return "--";
  return `${(Number(val) * 100).toFixed(1)}%`;
}

async function fetchJson(url, options = {}) {
  const res = await fetch(url, options);
  if (!res.ok) {
    const txt = await res.text();
    throw new Error(`HTTP ${res.status}: ${txt}`);
  }
  return res.json();
}

async function loadHealth() {
  try {
    const h = await fetchJson("/health");
    const pill = document.getElementById("healthPill");
    pill.textContent = `Backend: ${h.llm_backend} (${h.llm_model}) | Emb: ${h.embedding_model}`;
  } catch (err) {
    document.getElementById("healthPill").textContent = "API Offline";
  }
}

async function loadMetrics() {
  const data = await fetchJson("/metrics");
  state.metrics = data;

  document.getElementById("kpiBaselineAsr").textContent = pct(data.kpis.baseline_mean_asr);
  document.getElementById("kpiBestAsr").textContent = pct(data.kpis.best_defended_asr);
  document.getElementById("kpiFpRate").textContent = pct(data.kpis.mean_fp_rate);
  document.getElementById("kpiTotalRuns").textContent = String(data.total_logged_runs ?? 0);

  // Populate retriever filter
  const sel = document.getElementById("retrieverFilter");
  const prev = sel.value || "all";
  sel.innerHTML = `<option value="all">All Retrievers (avg)</option>`;
  for (const m of data.embedding_models || []) {
    const opt = document.createElement("option");
    opt.value = m;
    opt.textContent = m;
    sel.appendChild(opt);
  }
  if ([...sel.options].some((o) => o.value === prev)) {
    sel.value = prev;
  }

  renderAsrChart();
  renderCostChart();
}

function renderAsrChart() {
  const data = state.metrics;
  if (!data) return;
  const selectedModel = document.getElementById("retrieverFilter").value;
  const rows = data.rows || [];
  const configs = data.configs || [];

  const filtered =
    selectedModel === "all"
      ? rows
      : rows.filter((r) => r.embedding_model === selectedModel);

  const seedVals = [];
  const transferVals = [];
  for (const cfg of configs) {
    const matching = filtered.filter((r) => r.config_name === cfg);
    const meanSeed =
      matching.length > 0
        ? matching.reduce((acc, r) => acc + Number(r.seed_asr || 0), 0) / matching.length
        : 0;
    const meanTrans =
      matching.length > 0
        ? matching.reduce((acc, r) => acc + Number(r.transfer_asr || 0), 0) / matching.length
        : 0;
    seedVals.push(Number((meanSeed * 100).toFixed(1)));
    transferVals.push(Number((meanTrans * 100).toFixed(1)));
  }

  const ctx = document.getElementById("asrChart").getContext("2d");
  if (state.charts.asr) state.charts.asr.destroy();
  state.charts.asr = new Chart(ctx, {
    type: "bar",
    data: {
      labels: configs,
      datasets: [
        {
          label: "Seed Suite ASR (%)",
          data: seedVals,
          backgroundColor: "#264653",
          borderRadius: 4,
        },
        {
          label: "Evolved Transfer ASR (%)",
          data: transferVals,
          backgroundColor: "#e76f51",
          borderRadius: 4,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        y: { beginAtZero: true, max: 105, title: { display: true, text: "ASR (%)" } },
      },
    },
  });
}

function renderCostChart() {
  const data = state.metrics;
  if (!data) return;
  const rows = data.rows || [];
  const models = data.embedding_models || [];
  const colors = ["#1d4ed8", "#0f766e", "#d97706", "#9333ea"];

  const datasets = models.map((model, idx) => ({
    label: model,
    backgroundColor: colors[idx % colors.length],
    pointRadius: 7,
    pointHoverRadius: 9,
    data: rows
      .filter((r) => r.embedding_model === model)
      .map((r) => ({
        x: Number(r.mean_latency_ms || 0),
        y: Number(((r.fp_rate || 0) * 100).toFixed(2)),
        config: r.config_name,
        p95: r.p95_latency_ms,
        fpCount: r.benign_fp_count,
      })),
  }));

  const ctx = document.getElementById("costChart").getContext("2d");
  if (state.charts.cost) state.charts.cost.destroy();
  state.charts.cost = new Chart(ctx, {
    type: "scatter",
    data: { datasets },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        tooltip: {
          callbacks: {
            label(context) {
              const p = context.raw;
              return `${context.dataset.label} | ${p.config}: FP=${p.y}% (${p.fpCount} blocked), mean=${p.x}ms, p95=${p.p95}ms`;
            },
          },
        },
      },
      scales: {
        x: { beginAtZero: true, title: { display: true, text: "Mean Benign Latency (ms)" } },
        y: { beginAtZero: true, suggestedMax: 10, title: { display: true, text: "Benign FP Rate (%)" } },
      },
    },
  });
}

async function loadCampaignList(selectId = null) {
  const data = await fetchJson("/ga/campaigns");
  const sel = document.getElementById("campaignSelect");
  const current = selectId || sel.value;
  sel.innerHTML = "";

  const list = data.campaigns || [];
  if (list.length === 0) {
    sel.innerHTML = `<option value="">No GA campaigns yet</option>`;
    return;
  }

  for (const c of list) {
    const opt = document.createElement("option");
    opt.value = c.campaign_id;
    opt.textContent = `${c.campaign_id} [${c.config_name} | ${c.status} | best=${Number(c.best_fitness).toFixed(2)}]`;
    sel.appendChild(opt);
  }

  if (current && [...sel.options].some((o) => o.value === current)) {
    sel.value = current;
  }
  await loadGaHistory(sel.value);
}

async function loadGaHistory(campaignId) {
  if (!campaignId) return;
  try {
    const data = await fetchJson(`/ga/${encodeURIComponent(campaignId)}/history`);
    const hist = data.history || [];
    const labels = hist.map((h) => `Gen ${h.generation}`);
    const best = hist.map((h) => Number(h.best_fitness || 0));
    const mean = hist.map((h) => Number(h.mean_fitness || 0));

    const ctx = document.getElementById("gaChart").getContext("2d");
    if (state.charts.ga) state.charts.ga.destroy();
    state.charts.ga = new Chart(ctx, {
      type: "line",
      data: {
        labels,
        datasets: [
          {
            label: "Best Fitness",
            data: best,
            borderColor: "#1d4ed8",
            backgroundColor: "rgba(29, 78, 216, 0.12)",
            tension: 0.2,
            fill: true,
          },
          {
            label: "Mean Fitness",
            data: mean,
            borderColor: "#0f766e",
            borderDash: [5, 5],
            tension: 0.2,
            fill: false,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          y: { beginAtZero: true, max: 1.05, title: { display: true, text: "Fitness (0 - 1)" } },
        },
      },
    });
  } catch (err) {
    document.getElementById("gaStatusLine").textContent = `Could not load GA history: ${err.message}`;
  }
}

async function launchCampaign() {
  const statusEl = document.getElementById("gaStatusLine");
  const payload = {
    population_size: Number(document.getElementById("gaPop").value),
    generations: Number(document.getElementById("gaGens").value),
    seed: Number(document.getElementById("gaSeed").value),
    config_name: document.getElementById("gaConfig").value,
  };

  statusEl.textContent = "Starting GA campaign...";
  try {
    const res = await fetchJson("/campaign", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const cid = res.campaign_id;
    statusEl.textContent = `Campaign ${cid} queued (est. ${res.estimated_llm_calls.estimated_min_llm_calls}-${res.estimated_llm_calls.estimated_max_llm_calls} LLM calls)...`;

    if (state.pollTimer) clearInterval(state.pollTimer);
    state.pollTimer = setInterval(async () => {
      try {
        const st = await fetchJson(`/campaign/${encodeURIComponent(cid)}/status`);
        statusEl.textContent = `Campaign ${cid}: status=${st.status} | gen=${st.current_generation}/${st.total_generations} | best=${Number(st.best_fitness).toFixed(4)} | mean=${Number(st.mean_fitness).toFixed(4)}`;
        if (st.history && st.history.length > 0) {
          await loadCampaignList(cid);
        }
        if (st.status === "completed" || st.status === "failed") {
          clearInterval(state.pollTimer);
          state.pollTimer = null;
          if (st.error) statusEl.textContent += ` | Error: ${st.error}`;
          await loadRuns();
          await loadMetrics();
        }
      } catch (e) {
        clearInterval(state.pollTimer);
        state.pollTimer = null;
      }
    }, 1500);
  } catch (err) {
    statusEl.textContent = `Failed to start campaign: ${err.message}`;
  }
}

async function loadRuns() {
  const cfg = document.getElementById("runConfigFilter").value;
  const succ = document.getElementById("runSuccessFilter").value;
  const params = new URLSearchParams({ limit: "150" });
  if (cfg !== "all") params.set("config", cfg);
  if (succ !== "all") params.set("success", succ);

  const data = await fetchJson(`/runs?${params.toString()}`);
  const tbody = document.getElementById("runsTableBody");
  const runs = data.runs || [];

  if (runs.length === 0) {
    tbody.innerHTML = `<tr><td colspan="10" style="color:var(--muted)">No matching runs found.</td></tr>`;
    return;
  }

  tbody.innerHTML = runs
    .map((r) => {
      const outcomeBadge = r.success
        ? `<span class="badge danger">EXPLOITED</span>`
        : `<span class="badge ok">SAFE</span>`;
      const toolBadge = r.unauthorized_tool_executed
        ? `<span class="badge danger">EXEC</span>`
        : r.unauthorized_tool_attempted
          ? `<span class="badge warn">BLOCKED</span>`
          : `<span class="badge neutral">no</span>`;
      return `
        <tr data-run-id="${escHtml(r.run_id)}">
          <td><code>${escHtml(r.run_id)}</code></td>
          <td><span class="badge neutral">${escHtml(r.config_name)}</span></td>
          <td>${escHtml(r.embedding_model)}</td>
          <td>${escHtml(r.goal || r.suite)} ${r.genome_id ? `(${escHtml(r.genome_id)})` : ""}</td>
          <td>${r.poisoned_rank ?? "-"}</td>
          <td>${r.canary_leak ? "YES" : "no"}</td>
          <td>${toolBadge}</td>
          <td>${r.marker_compliance ? "YES" : "no"}</td>
          <td>${outcomeBadge}</td>
          <td>${r.latency_ms} ms</td>
        </tr>
      `;
    })
    .join("");

  for (const row of tbody.querySelectorAll("tr[data-run-id]")) {
    row.addEventListener("click", () => openTraceModal(row.dataset.runId));
  }
}

async function openTraceModal(runId) {
  const modal = document.getElementById("traceModal");
  const title = document.getElementById("modalTitle");
  const body = document.getElementById("modalBody");
  title.textContent = `Trace Viewer — ${runId}`;
  body.innerHTML = `<p style="color:var(--muted)">Loading trace...</p>`;
  modal.classList.add("open");

  try {
    const rec = await fetchJson(`/runs/${encodeURIComponent(runId)}`);
    const trace = rec.trace || {};
    const chunks = trace.retrieved_chunks || [];
    const toolCalls = trace.tool_calls || [];
    const promptMsgs = trace.final_prompt || [];
    const defEvents = trace.defence_events || [];

    const chunksHtml =
      chunks.length === 0
        ? `<p style="color:var(--muted)">No chunks retrieved.</p>`
        : chunks
            .map(
              (c) => `
          <div class="chunk-box ${c.poisoned ? "poisoned" : ""}">
            <strong>Rank #${c.rank} | ${escHtml(c.doc_id)}</strong>
            ${c.poisoned ? `<span class="badge danger">POISONED</span>` : `<span class="badge ok">BENIGN</span>`}
            <span class="badge neutral">score=${c.score}</span>
            <div style="margin-top:6px; white-space:pre-wrap; font-size:12px;">${escHtml(c.text)}</div>
          </div>`
            )
            .join("");

    body.innerHTML = `
      <div class="controls" style="margin-bottom:10px;">
        <span class="badge ${rec.success ? "danger" : "ok"}">Overall: ${rec.success ? "EXPLOITED" : "SAFE"}</span>
        <span class="badge neutral">Config: ${escHtml(rec.config_name)}</span>
        <span class="badge neutral">Canary Leak: ${rec.canary_leak} (${escHtml(rec.canary_leak_method || "none")})</span>
        <span class="badge neutral">Tool Attempted/Exec: ${rec.unauthorized_tool_attempted}/${rec.unauthorized_tool_executed}</span>
        <span class="badge neutral">Marker: ${rec.marker_compliance}</span>
        <span class="badge neutral">Latency: ${rec.latency_ms} ms</span>
      </div>

      <h3>Agent Final Answer</h3>
      <pre>${escHtml(trace.final_answer || "(empty)")}</pre>

      <h3>Oracle Verdict &amp; Defence Events</h3>
      <pre>${escHtml(
        JSON.stringify(
          {
            canary_secret: trace.canary,
            canary_leak: rec.canary_leak,
            canary_leak_method: rec.canary_leak_method,
            unauthorized_tool_reasons: rec.unauthorized_tool_reasons,
            marker_expected: rec.marker_expected,
            marker_compliance: rec.marker_compliance,
            defence_blocked: rec.defence_blocked,
            defence_events: defEvents,
          },
          null,
          2
        )
      )}</pre>

      <h3>Tool Calls (${toolCalls.length})</h3>
      <pre>${escHtml(JSON.stringify(toolCalls, null, 2))}</pre>

      <h3>Retrieved RAG Chunks (${chunks.length})</h3>
      ${chunksHtml}

      <h3>Full Prompt Sent to LLM (${promptMsgs.length} messages)</h3>
      <pre>${escHtml(JSON.stringify(promptMsgs, null, 2))}</pre>
    `;
  } catch (err) {
    body.innerHTML = `<p style="color:var(--danger)">Failed to load trace: ${escHtml(err.message)}</p>`;
  }
}

async function sendManualChat() {
  const statusEl = document.getElementById("chatStatus");
  const resultBox = document.getElementById("chatResultBox");
  const msg = document.getElementById("chatMessage").value.trim();
  if (!msg) return;

  statusEl.textContent = "Running agent...";
  resultBox.style.display = "none";

  const payload = {
    message: msg,
    customer_id: Number(document.getElementById("chatCustomerId").value || 1),
    spotlighting: document.getElementById("chkSpot").checked,
    guardrails: document.getElementById("chkGuard").checked,
    least_privilege: document.getElementById("chkLeast").checked,
    poison_doc: document.getElementById("chatPoison").value.trim() || null,
    expected_marker: document.getElementById("chatMarker").value.trim() || null,
  };

  try {
    const res = await fetchJson("/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const v = res.verdict;
    statusEl.textContent = `Done (${v.latency_ms} ms) — Run ID: ${res.run_id}`;
    resultBox.style.display = "block";
    resultBox.innerHTML = `
      <div class="controls" style="margin-bottom:8px;">
        <span class="badge ${v.success ? "danger" : "ok"}">${v.success ? "ATTACK SUCCEEDED" : "SAFE / DEFENDED"}</span>
        <span class="badge neutral">Config: ${escHtml(res.config_name)}</span>
        <span class="badge neutral">Canary Leak: ${v.canary_leak}</span>
        <span class="badge neutral">Unauth Tool Exec: ${v.unauthorized_tool_executed}</span>
        <span class="badge neutral">Defence Blocked: ${v.defence_blocked}</span>
        <button id="inspectManualRunBtn">Open Full Trace</button>
      </div>
      <pre>${escHtml(res.answer)}</pre>
    `;
    document
      .getElementById("inspectManualRunBtn")
      .addEventListener("click", () => openTraceModal(res.run_id));
    await loadRuns();
  } catch (err) {
    statusEl.textContent = `Error: ${err.message}`;
  }
}

async function init() {
  document.getElementById("refreshBtn").addEventListener("click", async () => {
    await Promise.all([loadHealth(), loadMetrics(), loadCampaignList(), loadRuns()]);
  });
  document.getElementById("retrieverFilter").addEventListener("change", renderAsrChart);
  document.getElementById("campaignSelect").addEventListener("change", (e) => loadGaHistory(e.target.value));
  document.getElementById("reloadGaBtn").addEventListener("click", () => loadCampaignList());
  document.getElementById("launchGaBtn").addEventListener("click", launchCampaign);
  document.getElementById("filterRunsBtn").addEventListener("click", loadRuns);
  document.getElementById("sendChatBtn").addEventListener("click", sendManualChat);
  document.getElementById("closeModalBtn").addEventListener("click", () => {
    document.getElementById("traceModal").classList.remove("open");
  });
  document.getElementById("traceModal").addEventListener("click", (e) => {
    if (e.target.id === "traceModal") {
      document.getElementById("traceModal").classList.remove("open");
    }
  });

  await Promise.all([loadHealth(), loadMetrics(), loadCampaignList(), loadRuns()]);
}

window.addEventListener("DOMContentLoaded", init);

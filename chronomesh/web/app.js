"use strict";

const TYPE_COLORS = {
  shared: "#22d3ee",
  procedural: "#a78bfa",
  semantic: "#10b981",
  episodic: "#38bdf8",
  working: "#f59e0b",
  superseded: "#f43f5e",
};

const state = {
  datapackId: "dp-fincore-adlc",
  snapshot: null,
  benchmark: null,
  selectedNodeId: null,
  currentStep: 6,
  totalSessions: 6,
  layoutNodes: [],
  replaying: false,
};

async function apiJson(url, opts = {}) {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...opts,
  });
  const data = await res.json();
  if (!res.ok) {
    throw new Error(data.error || `HTTP ${res.status}`);
  }
  return data;
}

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function renderSessionButtons() {
  const host = document.getElementById("sessionButtons");
  host.innerHTML = "";
  for (let i = 1; i <= state.totalSessions; i++) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `step-btn${state.currentStep === i ? " active" : ""}`;
    btn.textContent = `S${i}`;
    btn.addEventListener("click", () => replayUpTo(i));
    host.appendChild(btn);
  }
}

function renderTimeline(timeline) {
  const host = document.getElementById("timelineCards");
  if (!timeline || !timeline.length) {
    host.innerHTML = '<p class="muted-note">Click S1-S6 to step through multi-agent sessions.</p>';
    return;
  }
  host.innerHTML = timeline
    .map((s, idx) => {
      const hasCon = s.contradictions_resolved > 0;
      const badge = hasCon
        ? `<span class="pill pill-superseded">${s.contradictions_resolved} Override${s.contradictions_resolved > 1 ? "s" : ""}</span>`
        : `<span class="pill pill-active">+${s.memories_added} mem</span>`;
      return `
        <div class="t-card${hasCon ? " has-conflict" : ""}">
          <div class="t-head">
            <span>S${idx + 1} · ${escapeHtml(s.agent_id)}</span>
            ${badge}
          </div>
          <div class="t-title">${escapeHtml(s.title.replace(/^Session \d+:\s*/, ""))}</div>
          <div class="t-meta">Saved ${s.token_savings_pct.toFixed(1)}% tokens (${s.prompt_tokens_used}/${s.baseline_tokens_estimate})</div>
        </div>
      `;
    })
    .join("");
}

function updateKpis() {
  const snap = state.snapshot;
  if (!snap) return;
  const st = snap.stats;
  document.getElementById("kpiMemories").textContent = `${st.active_memories} / ${st.total_memories}`;
  document.getElementById("kpiMemSub").textContent = `${st.edges} graph links · ${st.decision_traces} traces`;
  document.getElementById("kpiContradictions").textContent = String(st.contradictions_resolved);

  const savingsVal = state.benchmark
    ? state.benchmark.summary.chronomesh_token_savings_pct
    : st.avg_token_savings_pct;
  document.getElementById("kpiSavings").textContent = `${Number(savingsVal).toFixed(1)}%`;

  if (state.benchmark) {
    document.getElementById("kpiLatency").textContent = `${state.benchmark.summary.chronomesh_latency_p50_ms.toFixed(2)} ms`;
    document.getElementById("kpiRecallSub").textContent =
      `Recall@3: ${state.benchmark.summary.chronomesh_recall_at_3.toFixed(1)}% · Stale Leak: ${state.benchmark.summary.chronomesh_stale_leakage_pct.toFixed(1)}%`;
  }

  const pill = document.getElementById("auditPill");
  if (st.audit_valid) {
    pill.textContent = `SHA-256 Audit: VALID (${st.decision_traces})`;
    pill.className = "status-pill status-ok";
  } else {
    pill.textContent = "SHA-256 Audit: TAMPERED";
    pill.className = "status-pill status-err";
  }
}

function computeGraphLayout(nodes, edges, width, height) {
  const padX = 76;
  const padY = 48;
  const n = nodes.length;
  const cx = width / 2;
  const cy = height / 2;
  const rx = Math.max(120, width * 0.37);
  const ry = Math.max(100, height * 0.36);

  // Deterministic circular-stratified initial placement grouped by session order
  const pos = nodes.map((m, i) => {
    const angle = (2 * Math.PI * i) / Math.max(1, n) - Math.PI / 2;
    const ring = m.status === "superseded" ? 0.56 : 0.94;
    return {
      ...m,
      x: cx + Math.cos(angle) * rx * ring,
      y: cy + Math.sin(angle) * ry * ring,
      vx: 0,
      vy: 0,
    };
  });

  const byId = new Map(pos.map((p) => [p.memory_id, p]));

  // Lightweight deterministic force relaxation (55 iterations, zero jitter)
  for (let iter = 0; iter < 55; iter++) {
    for (let i = 0; i < pos.length; i++) {
      for (let j = i + 1; j < pos.length; j++) {
        const a = pos[i];
        const b = pos[j];
        let dx = b.x - a.x;
        let dy = b.y - a.y;
        const dist = Math.hypot(dx, dy) || 0.1;
        const minDist = 78;
        if (dist < minDist) {
          const push = ((minDist - dist) / dist) * 0.45;
          a.x -= dx * push;
          a.y -= dy * push;
          b.x += dx * push;
          b.y += dy * push;
        }
      }
    }
    for (const e of edges) {
      const s = byId.get(e.source_id);
      const t = byId.get(e.target_id);
      if (!s || !t) continue;
      const dx = t.x - s.x;
      const dy = t.y - s.y;
      const dist = Math.hypot(dx, dy) || 0.1;
      const targetDist = e.relation === "SUPERSEDES" ? 112 : 138;
      const pull = ((dist - targetDist) / dist) * 0.04;
      s.x += dx * pull;
      s.y += dy * pull;
      t.x -= dx * pull;
      t.y -= dy * pull;
    }
    for (const p of pos) {
      p.x = Math.max(padX, Math.min(width - padX, p.x));
      p.y = Math.max(padY, Math.min(height - padY, p.y));
    }
  }
  return pos;
}

function drawGraph() {
  const canvas = document.getElementById("memoryCanvas");
  const snap = state.snapshot;
  if (!canvas || !snap) return;

  const rect = canvas.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  const width = Math.max(320, Math.floor(rect.width));
  const height = Math.max(300, Math.floor(rect.height));
  canvas.width = Math.floor(width * dpr);
  canvas.height = Math.floor(height * dpr);

  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, width, height);

  // Subtle background grid
  ctx.strokeStyle = "rgba(34, 49, 79, 0.35)";
  ctx.lineWidth = 1;
  for (let gx = 40; gx < width; gx += 40) {
    ctx.beginPath();
    ctx.moveTo(gx, 0);
    ctx.lineTo(gx, height);
    ctx.stroke();
  }
  for (let gy = 40; gy < height; gy += 40) {
    ctx.beginPath();
    ctx.moveTo(0, gy);
    ctx.lineTo(width, gy);
    ctx.stroke();
  }

  const layout = computeGraphLayout(snap.nodes, snap.edges, width, height);
  state.layoutNodes = layout;
  const byId = new Map(layout.map((n) => [n.memory_id, n]));

  // Draw edges
  for (const e of snap.edges) {
    const src = byId.get(e.source_id);
    const dst = byId.get(e.target_id);
    if (!src || !dst) continue;

    const isSuper = e.relation === "SUPERSEDES";
    ctx.save();
    ctx.beginPath();
    ctx.moveTo(src.x, src.y);
    ctx.lineTo(dst.x, dst.y);
    ctx.strokeStyle = isSuper ? "rgba(244, 63, 94, 0.85)" : "rgba(56, 189, 248, 0.32)";
    ctx.lineWidth = isSuper ? 2.4 : 1.2;
    if (isSuper) {
      ctx.setLineDash([6, 4]);
    }
    ctx.stroke();

    // Directional arrowhead for SUPERSEDES edges
    if (isSuper) {
      const ang = Math.atan2(dst.y - src.y, dst.x - src.x);
      const ax = dst.x - Math.cos(ang) * 20;
      const ay = dst.y - Math.sin(ang) * 20;
      ctx.setLineDash([]);
      ctx.fillStyle = "#f43f5e";
      ctx.beginPath();
      ctx.moveTo(ax, ay);
      ctx.lineTo(ax - 9 * Math.cos(ang - 0.45), ay - 9 * Math.sin(ang - 0.45));
      ctx.lineTo(ax - 9 * Math.cos(ang + 0.45), ay - 9 * Math.sin(ang + 0.45));
      ctx.closePath();
      ctx.fill();
    }
    ctx.restore();
  }

  // Draw nodes
  for (const node of layout) {
    const isSup = node.status === "superseded";
    const isSelected = node.memory_id === state.selectedNodeId;
    const color = isSup ? TYPE_COLORS.superseded : (TYPE_COLORS[node.memory_type] || "#22d3ee");
    const radius = isSup ? 12 : (11 + Math.round(node.retention_score * 6));

    if (isSelected) {
      ctx.beginPath();
      ctx.arc(node.x, node.y, radius + 7, 0, Math.PI * 2);
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 2;
      ctx.stroke();
    }

    ctx.beginPath();
    ctx.arc(node.x, node.y, radius, 0, Math.PI * 2);
    ctx.fillStyle = color;
    ctx.globalAlpha = isSup ? 0.55 : 0.92;
    ctx.fill();
    ctx.globalAlpha = 1.0;
    ctx.strokeStyle = "#060a12";
    ctx.lineWidth = 2;
    ctx.stroke();

    // Short readable label pill underneath each node
    const rawLabel = node.fact_key || node.memory_type;
    const shortLabel = rawLabel.length > 18 ? rawLabel.slice(0, 17) + "…" : rawLabel;
    ctx.font = "600 10.5px Inter, Segoe UI, sans-serif";
    const tw = ctx.measureText(shortLabel).width;
    const lx = node.x - tw / 2 - 5;
    const ly = node.y + radius + 5;
    ctx.fillStyle = "rgba(7, 11, 20, 0.88)";
    ctx.fillRect(lx, ly, tw + 10, 16);
    ctx.fillStyle = isSup ? "#fda4af" : "#e2e8f0";
    ctx.fillText(shortLabel, node.x - tw / 2, ly + 11.5);
  }
}

function renderInspector(node) {
  const host = document.getElementById("nodeInspector");
  if (!node) {
    host.innerHTML = '<p class="muted-note">Select a memory node on the graph to inspect details.</p>';
    return;
  }
  const statusPill =
    node.status === "superseded"
      ? '<span class="pill pill-superseded">SUPERSEDED</span>'
      : '<span class="pill pill-active">ACTIVE</span>';

  const promoteBtn =
    node.status === "active" && node.memory_type !== "shared"
      ? `<button id="btnPromoteNode" class="btn btn-secondary" type="button">Promote to SHARED Memory</button>`
      : "";

  host.innerHTML = `
    <div class="item-top">
      <span class="mono">${escapeHtml(node.memory_id)}</span>
      ${statusPill}
    </div>
    <div>${escapeHtml(node.content)}</div>
    <div class="kv-grid">
      <div class="kv-box"><span>Agent</span><strong>${escapeHtml(node.agent_id)}</strong></div>
      <div class="kv-box"><span>Session</span><strong>${escapeHtml(node.session_id)}</strong></div>
      <div class="kv-box"><span>Memory Type</span><strong>${escapeHtml(node.memory_type.toUpperCase())}</strong></div>
      <div class="kv-box"><span>Fact Slot</span><strong>${escapeHtml(node.fact_key || "freeform")}</strong></div>
      <div class="kv-box"><span>Ebbinghaus Retention</span><strong>${(node.retention_score * 100).toFixed(1)}%</strong></div>
      <div class="kv-box"><span>Stability / Hits</span><strong>${node.stability_days.toFixed(1)}d · ${node.access_count} hits</strong></div>
    </div>
    ${node.superseded_by ? `<div class="muted-note">Superseded by: <span class="mono">${escapeHtml(node.superseded_by)}</span></div>` : ""}
    ${promoteBtn}
  `;

  const pBtn = document.getElementById("btnPromoteNode");
  if (pBtn) {
    pBtn.addEventListener("click", async () => {
      await apiJson("/api/memories/promote", {
        method: "POST",
        body: JSON.stringify({ memory_id: node.memory_id, target_type: "shared" }),
      });
      await refreshGraph();
    });
  }
}

function renderContradictions(contradictions) {
  const host = document.getElementById("contradictionList");
  if (!contradictions || !contradictions.length) {
    host.innerHTML = '<p class="muted-note">No temporal contradictions detected yet at this session step.</p>';
    return;
  }
  host.innerHTML = contradictions
    .slice()
    .reverse()
    .map(
      (c) => `
      <div class="item-card conflict-card">
        <div class="item-top">
          <strong>${escapeHtml(c.fact_key)}</strong>
          <span class="pill pill-superseded">conf ${(c.confidence * 100).toFixed(0)}%</span>
        </div>
        <div class="muted-note">${escapeHtml(c.reason)}</div>
        <div class="mono muted-note">${escapeHtml(c.old_memory_id)} → superseded by → ${escapeHtml(c.new_memory_id)}</div>
      </div>
    `
    )
    .join("");
}

function renderTraces(traces, audit) {
  const banner = document.getElementById("auditSummary");
  banner.innerHTML = audit.valid
    ? `<strong>Chain Verified:</strong> ${audit.count} decision traces intact · Head SHA-256: <span class="mono">${escapeHtml((audit.head_hash || "").slice(0, 28))}…</span>`
    : `<strong>Audit Broken:</strong> ${escapeHtml(audit.reason || "tampered")}`;

  const host = document.getElementById("traceList");
  if (!traces || !traces.length) {
    host.innerHTML = '<p class="muted-note">No decision traces logged yet.</p>';
    return;
  }
  host.innerHTML = traces
    .slice()
    .reverse()
    .map(
      (t) => `
      <div class="item-card">
        <div class="item-top">
          <strong>${escapeHtml(t.agent_id)} · ${escapeHtml(t.session_id)}</strong>
          <span class="pill pill-active">-${t.token_savings_pct.toFixed(1)}% tokens</span>
        </div>
        <div>${escapeHtml(t.query)}</div>
        <div class="muted-note">${escapeHtml(t.decision_summary)}</div>
        <div class="mono muted-note">sha256: ${escapeHtml(t.entry_hash.slice(0, 32))}…</div>
      </div>
    `
    )
    .join("");
}

function renderBenchmark(report) {
  if (!report) return;
  const barsHost = document.getElementById("benchmarkBars");
  const colors = ["#64748b", "#f59e0b", "#10b981"];

  barsHost.innerHTML = report.strategies
    .map((s, i) => {
      const col = colors[i % colors.length];
      return `
        <div class="bar-group">
          <div class="bar-head">
            <span>${escapeHtml(s.strategy)}</span>
            <strong>Contradiction Acc: ${s.contradiction_accuracy_pct.toFixed(0)}% · Savings: ${s.token_savings_pct.toFixed(1)}%</strong>
          </div>
          <div class="bar-track">
            <div class="bar-fill" style="width:${Math.max(4, s.contradiction_accuracy_pct)}%; background:${col};"></div>
          </div>
        </div>
      `;
    })
    .join("");

  const tblHost = document.getElementById("benchmarkTableWrap");
  tblHost.innerHTML = `
    <table>
      <thead>
        <tr>
          <th>Strategy</th>
          <th>Recall@3</th>
          <th>Contradiction Acc</th>
          <th>Stale Leak</th>
          <th>p50 ms</th>
          <th>Token Savings</th>
        </tr>
      </thead>
      <tbody>
        ${report.strategies
          .map(
            (s) => `
          <tr>
            <td>${escapeHtml(s.strategy)}</td>
            <td>${s.recall_at_3.toFixed(1)}%</td>
            <td>${s.contradiction_accuracy_pct.toFixed(1)}%</td>
            <td>${s.stale_fact_leakage_pct.toFixed(1)}%</td>
            <td>${s.latency_p50_ms.toFixed(2)}</td>
            <td><strong>${s.token_savings_pct.toFixed(1)}%</strong></td>
          </tr>
        `
          )
          .join("")}
      </tbody>
    </table>
  `;
}

async function refreshGraph() {
  const snap = await apiJson(`/api/graph?datapack_id=${encodeURIComponent(state.datapackId)}`);
  state.snapshot = snap;
  if (!state.selectedNodeId && snap.nodes.length) {
    const newestActive = snap.nodes.slice().reverse().find((n) => n.status === "active") || snap.nodes[0];
    state.selectedNodeId = newestActive.memory_id;
  }
  updateKpis();
  renderTimeline(snap.timeline);
  renderContradictions(snap.contradictions);
  renderTraces(snap.traces, snap.audit);
  drawGraph();
  const sel = snap.nodes.find((n) => n.memory_id === state.selectedNodeId) || snap.nodes[0];
  renderInspector(sel);
}

async function loadBenchmark(refresh = false) {
  const report = await apiJson(`/api/benchmark${refresh ? "?refresh=1" : ""}`);
  state.benchmark = report;
  renderBenchmark(report);
  updateKpis();
}

async function replayUpTo(step) {
  state.currentStep = step;
  renderSessionButtons();
  const res = await apiJson("/api/replay", {
    method: "POST",
    body: JSON.stringify({ datapack_id: state.datapackId, up_to_session: step }),
  });
  state.snapshot = { ...res.snapshot, timeline: res.timeline };
  state.selectedNodeId = res.snapshot.nodes.length
    ? res.snapshot.nodes[res.snapshot.nodes.length - 1].memory_id
    : null;
  updateKpis();
  renderTimeline(res.timeline);
  renderContradictions(res.snapshot.contradictions);
  renderTraces(res.snapshot.traces, res.snapshot.audit);
  drawGraph();
  const sel = res.snapshot.nodes.find((n) => n.memory_id === state.selectedNodeId);
  renderInspector(sel);
}

async function runContextSearch() {
  const query = document.getElementById("searchInput").value.trim();
  if (!query) return;
  const includeSup = document.getElementById("chkSuperseded").checked;
  const packSummary = document.getElementById("packSummary");
  const resultsHost = document.getElementById("searchResults");

  if (!includeSup) {
    const pack = await apiJson("/api/context-pack", {
      method: "POST",
      body: JSON.stringify({
        datapack_id: state.datapackId,
        query,
        agent_id: "judge-explorer",
        session_id: "S-Interactive",
        token_budget: 280,
        top_k: 5,
      }),
    });
    packSummary.classList.remove("hidden");
    packSummary.innerHTML =
      `<strong>Context Pack Compiled in ${pack.latency_ms.toFixed(2)} ms:</strong> ` +
      `Used <strong>${pack.prompt_tokens_used}</strong> tokens vs <strong>${pack.baseline_tokens_estimate}</strong> full-history baseline ` +
      `(<strong>${pack.token_savings_pct.toFixed(1)}% saved</strong>, ${pack.superseded_filtered} stale superseded facts excluded).`;
    renderSearchHits(pack.hits, resultsHost);
    await refreshGraph();
  } else {
    const res = await apiJson("/api/search", {
      method: "POST",
      body: JSON.stringify({
        datapack_id: state.datapackId,
        query,
        top_k: 6,
        include_superseded: true,
      }),
    });
    packSummary.classList.remove("hidden");
    packSummary.innerHTML = `<strong>Historical Audit Search:</strong> Showing both active and superseded memories for forensic comparison.`;
    renderSearchHits(res.hits, resultsHost);
  }
}

function renderSearchHits(hits, host) {
  if (!hits || !hits.length) {
    host.innerHTML = '<p class="muted-note">No matching memories found.</p>';
    return;
  }
  host.innerHTML = hits
    .map((h) => {
      const m = h.memory;
      const cls = m.status === "superseded" ? "pill-superseded" : "pill-active";
      return `
        <div class="item-card">
          <div class="item-top">
            <span><strong>${escapeHtml(m.agent_id)}</strong> · ${escapeHtml(m.memory_type.toUpperCase())}</span>
            <span class="pill ${cls}">${escapeHtml(m.status)} · score ${h.final_score.toFixed(3)}</span>
          </div>
          <div>${escapeHtml(m.content)}</div>
          <div class="score-row">
            <span>BM25: ${h.bm25_score.toFixed(2)}</span>
            <span>Vector: ${h.vector_score.toFixed(2)}</span>
            <span>Retention: ${(h.retention_score * 100).toFixed(0)}%</span>
            <span>~${h.token_estimate} tokens</span>
          </div>
        </div>
      `;
    })
    .join("");
}

function wireEvents() {
  // Canvas click selects node
  const canvas = document.getElementById("memoryCanvas");
  canvas.addEventListener("click", (ev) => {
    const rect = canvas.getBoundingClientRect();
    const mx = ev.clientX - rect.left;
    const my = ev.clientY - rect.top;
    let best = null;
    let bestDist = 28;
    for (const n of state.layoutNodes) {
      const d = Math.hypot(n.x - mx, n.y - my);
      if (d < bestDist) {
        best = n;
        bestDist = d;
      }
    }
    if (best) {
      state.selectedNodeId = best.memory_id;
      drawGraph();
      renderInspector(best);
    }
  });

  window.addEventListener("resize", () => drawGraph());

  // Auto-play 6-session replay
  document.getElementById("btnAutoReplay").addEventListener("click", async () => {
    if (state.replaying) return;
    state.replaying = true;
    const btn = document.getElementById("btnAutoReplay");
    btn.disabled = true;
    btn.textContent = "Replaying...";
    try {
      for (let s = 1; s <= state.totalSessions; s++) {
        await replayUpTo(s);
        await new Promise((r) => setTimeout(r, 650));
      }
    } finally {
      state.replaying = false;
      btn.disabled = false;
      btn.textContent = "Play 4-Agent Replay";
    }
  });

  document.getElementById("btnRunBench").addEventListener("click", () => loadBenchmark(true));

  // Meko mode switcher
  const modeSel = document.getElementById("mekoModeSelect");
  const liveBar = document.getElementById("mekoLiveBar");
  modeSel.addEventListener("change", async () => {
    const mode = modeSel.value;
    liveBar.classList.toggle("hidden", mode !== "live-meko");
    const res = await apiJson("/api/meko/config", {
      method: "POST",
      body: JSON.stringify({ mode }),
    });
    document.getElementById("mekoPingMsg").textContent = res.ping.reachable
      ? `Connected to live Meko (${res.status.base_url})`
      : res.ping.note || `Live Meko unreachable — local fallback active (${res.ping.last_event || "offline"})`;
  });

  document.getElementById("btnSaveMeko").addEventListener("click", async () => {
    const res = await apiJson("/api/meko/config", {
      method: "POST",
      body: JSON.stringify({
        mode: "live-meko",
        base_url: document.getElementById("mekoUrlInput").value.trim(),
        api_key: document.getElementById("mekoKeyInput").value.trim(),
      }),
    });
    document.getElementById("mekoPingMsg").textContent = res.ping.reachable
      ? `Connected to live Meko at ${res.status.base_url}`
      : `Unreachable (${res.ping.last_event}) — deterministic local fallback active`;
  });

  // Search form
  document.getElementById("searchForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    await runContextSearch();
  });

  // Presets for live contradiction demo
  document.getElementById("btnPresetRate").addEventListener("click", () => {
    document.getElementById("memAgent").value = "sre-responder";
    document.getElementById("memType").value = "shared";
    document.getElementById("memFactKey").value = "api.rate_limit";
    document.getElementById("memFactVal").value = "2000 req/min burst 4000";
    document.getElementById("memContent").value =
      "Peak holiday traffic override: Public API gateway rate limit raised to 2000 req/min per tenant with 4000 burst.";
  });

  document.getElementById("btnPresetDb").addEventListener("click", () => {
    document.getElementById("memAgent").value = "codex-secops";
    document.getElementById("memType").value = "procedural";
    document.getElementById("memFactKey").value = "compliance.log_retention";
    document.getElementById("memFactVal").value = "365-days-immutable";
    document.getElementById("memContent").value =
      "Compliance rule: Retain signed decision trace logs in immutable storage for 365 days across EU regions.";
  });

  // Add memory form
  document.getElementById("addMemoryForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    const content = document.getElementById("memContent").value.trim();
    const statusEl = document.getElementById("addMemoryStatus");
    if (!content) {
      statusEl.textContent = "Please enter a memory statement.";
      return;
    }
    const res = await apiJson("/api/memories", {
      method: "POST",
      body: JSON.stringify({
        datapack_id: state.datapackId,
        agent_id: document.getElementById("memAgent").value,
        memory_type: document.getElementById("memType").value,
        fact_key: document.getElementById("memFactKey").value.trim() || null,
        fact_value: document.getElementById("memFactVal").value.trim() || null,
        content,
      }),
    });
    const nCon = (res.contradictions || []).length;
    statusEl.textContent = nCon > 0
      ? `Committed ${res.memory.memory_id} — auto-superseded ${nCon} conflicting fact(s)!`
      : `Committed ${res.memory.memory_id} to shared datapack.`;
    state.selectedNodeId = res.memory.memory_id;
    document.getElementById("memContent").value = "";
    await refreshGraph();
  });

  // Verify audit chain button
  document.getElementById("btnVerifyAudit").addEventListener("click", async () => {
    const audit = await apiJson(`/api/audit/verify?datapack_id=${encodeURIComponent(state.datapackId)}`);
    renderTraces(state.snapshot ? state.snapshot.traces : [], audit);
  });
}

async function boot() {
  renderSessionButtons();
  wireEvents();
  await Promise.all([refreshGraph(), loadBenchmark(false)]);
  await runContextSearch();
}

boot().catch((err) => {
  console.error("ChronoMesh boot failed:", err);
});

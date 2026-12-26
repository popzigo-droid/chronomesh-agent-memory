# ChronoMesh — Persistent Multi-Agent Memory & Meko Context Engine

> **Built for ContextCon: Remember Everything (YugabyteDB / HackerEarth)**
> Solving **Cross-Agent Context Silos**, **Temporal Contradictions**, **Token Bloat**, and **Enterprise Auditability** with **Meko Datapacks**, **SQLite FTS5 + Vector Hybrid Retrieval**, **Ebbinghaus Memory Decay**, and **SHA-256 Decision Trace Chains**.

- **Demo Video (1080p, 2:07, Unlisted):** https://youtu.be/9hFrvXEqHUQ

## 60-Second Judge Quick-Verify

1. Run **`python -m unittest discover -s tests -v`** (zero `pip install`) -> **`28/28 PASS (EXIT=0)`** covering FTS5/vector hybrid retrieval, Ebbinghaus decay, dual-layer contradiction superseding, SHA-256 audit tampering, MCP JSON-RPC 2.0, HTTP CSP/security headers, and numeric bounds clamping.
2. Run **`python run_demo.py --benchmark-only`** -> reproduces **`100.0%` Recall@3, `100.0%` Contradiction Accuracy, `0.0%` Stale Leakage, `95.0%` Token Savings**.
3. Run **`python run_demo.py --port 8787`**, open `http://127.0.0.1:8787`, click **Play 4-Agent Replay**, then click **Preset: Override Rate Limit (2000 req/min)** to observe a live `SUPERSEDES` graph edge and hash-chained trace.

---

## Why ChronoMesh?

Multi-agent engineering teams run **Claude Code**, **Cursor**, **Codex**, and **SRE responders** across dozens of sessions. Traditional RAG and raw prompt stuffing fail in three measurable ways:

1. **Temporal Contradiction Leakage (83–100% failure rate in naive RAG):** When Session 1 says *"Use Redis standalone & HS256 JWT"* and Session 3's security audit says *"Redis is prohibited; migrate to YugabyteDB distributed tables & RS256 JWKS"*, standard BM25/vector stores return **both** memories—causing coding agents to re-introduce deprecated architectures.
2. **Token Explosion:** Stuffing full multi-session transcripts burns 1,400+ prompt tokens per turn even when an agent only needs 70 tokens of authoritative facts.
3. **Black-Box Decisions:** Compliance teams cannot cryptographically prove *which* memory snapshot guided an automated agent action.

**ChronoMesh** layers deterministic temporal memory intelligence directly on top of **Meko**'s 5-layer memory model (`working`, `episodic`, `semantic`, `procedural`, `shared`) and Datapack boundaries:

- **Pluggable Meko Context Engine Adapter (`live-meko` + `offline-deterministic`):** Mirrors Meko's REST `/api/v1` endpoints (`/datapacks`, `/memories`, `/memories/search`, `/memories/{id}/promote`, `/conversations/{id}/messages`) and exposes a full **JSON-RPC 2.0 MCP Server** (both `stdio` and HTTP `/mcp`). Judges can test immediately offline with zero API keys or connect directly to a live local/hosted Meko server.
- **Hybrid SQLite FTS5 BM25 + L2 Vector Cosine + Ebbinghaus Decay:** Zero external pip packages; runs in ~7 ms p50 using Python 3 standard library (`sqlite3` FTS5 + 384-dim signed feature-hashed unigram/bigram/trigram embeddings + spaced-repetition stability reinforcement).
- **Automatic Temporal Contradiction Detector & Fact Superseding:** Detects structured `fact_key` overrides, semantic polarity flips (`prohibited`, `deprecated`, `never`), migration cues, and numeric parameter changes (`120 req/min -> 600 req/min`), marking obsolete facts `SUPERSEDED` with directional `SUPERSEDES` graph edges while preserving full historical audit access.
- **Tamper-Evident SHA-256 Decision Trace Chain:** Every compiled context pack appends a hash-chained `DecisionTrace` verifiable via `verify_audit_chain()`.
- **Interactive Dark Web UI Dashboard:** Live 2D Canvas temporal knowledge graph, 6-session 4-agent replay scrubber, real-time contradiction injector, hybrid score breakdown, and live benchmark panel.

---

## Architecture

```text
  Claude Code / Cursor / Codex / SRE Agent
         │                      │
         │ MCP (stdio / HTTP)   │ REST (/api/*)
         ▼                      ▼
  ┌──────────────────────────────────────────────────────┐
  │            ChronoMesh MCP & HTTP Server              │
  │  • JSON-RPC 2.0 MCP (/mcp & stdio)                   │
  │  • Dark Interactive Web UI (http://127.0.0.1:8787)   │
  └──────────────────────────┬───────────────────────────┘
                             │
                             ▼
  ┌──────────────────────────────────────────────────────┐
  │            MekoContextAdapter (Pluggable)            │
  │  • live-meko: HTTP Bearer sync -> Meko /api/v1       │
  │  • offline-deterministic: 100% local reproducible    │
  └──────────────────────────┬───────────────────────────┘
                             │
                             ▼
  ┌──────────────────────────────────────────────────────┐
  │               ChronoMeshStore (SQLite)               │
  │  ┌──────────────┐ ┌──────────────┐ ┌──────────────┐  │
  │  │ FTS5 BM25 +  │ │ Ebbinghaus   │ │ Contradiction│  │
  │  │ 384d Vector  │ │ Decay & Spcd │ │ Detector &   │  │
  │  │ Hybrid Index │ │ Repetition   │ │ Superseding  │  │
  │  └──────────────┘ └──────────────┘ └──────────────┘  │
  │  ┌────────────────────────────────────────────────┐  │
  │  │ Knowledge Graph Edges + SHA-256 Audit Chain    │  │
  │  └────────────────────────────────────────────────┘  │
  └──────────────────────────────────────────────────────┘
```

---

## Measured Benchmark Results

Evaluated deterministically on a **60-memory, 4-agent, 8-session engineering corpus** containing **6 planted temporal contradictions** and **18 cross-session queries** (`python run_demo.py --benchmark-only`):

| Strategy | Recall@3 | Recall@5 | MRR | Contradiction Acc | Stale Leakage | Latency p50 | Avg Tokens | Token Savings |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline: Full-History Stuffing | 100.0% | 100.0% | 0.167 | 0.0% | 100.0% | 0.05 ms | 1405 | **0.0%** |
| BM25-Only (No Decay / No Superseding) | 100.0% | 100.0% | 1.000 | 16.7% | 83.3% | 7.61 ms | 66 | **95.3%** |
| **ChronoMesh Hybrid + Ebbinghaus + Superseding** | **100.0%** | **100.0%** | **1.000** | **100.0%** | **0.0%** | **7.05 ms** | **70** | **95.0%** |

> Key takeaway: Pure BM25 saves tokens but leaks stale contradicted facts on **83.3%** of override queries. ChronoMesh achieves **100.0% Recall@3**, **100.0% Contradiction Accuracy**, **0.0% Stale Fact Leakage**, and **95.0% Token Savings** in **~7 ms**.

---

## Quickstart (Zero External Dependencies — Python 3.10+)

No `pip install`, no `npm install`, no credit card or API keys required to evaluate:

```bash
# 1. Run the full automated test suite (28 unit + integration + live-Meko + MCP + HTTP hardening tests)
python -m unittest discover -s tests -v

# 2. Run the quantitative benchmark and regenerate benchmark_results.json
python run_demo.py --benchmark-only

# 3. Launch the interactive Web UI dashboard, REST API, and HTTP /mcp endpoint
python run_demo.py --port 8787
```

Then open **`http://127.0.0.1:8787`** in your browser:
- Click **`Play 4-Agent Replay`** or step **`S1` -> `S6`** to watch Claude Code, Cursor, Codex, and SRE build a shared Meko datapack and automatically supersede outdated Redis, HS256 JWT, rate-limit, and single-region decisions.
- Click any graph node to inspect its **Ebbinghaus retention score**, stability half-life, and promote `working` notes to `shared` memory.
- Use **`Preset: Override Rate Limit`** to inject a live conflicting fact and watch ChronoMesh immediately create a dashed crimson `SUPERSEDES` edge.

---

## Connecting to Live Meko (Local Open-Source or Hosted Cloud)

### Option A: Environment Variables / CLI
```bash
# Connect to local open-source Meko (github.com/yugabyte/meko) or hosted Meko API
set CHRONOMESH_MEKO_MODE=live-meko
set MEKO_BASE_URL=http://127.0.0.1:7777/api/v1
set MEKO_API_KEY=your_meko_token_optional
python run_demo.py --meko-mode live-meko --port 8787
```

### Option B: Dashboard Toggle
Switch **Meko Mode** in the top header bar from **`Offline Deterministic`** to **`Live Meko HTTP`**, enter your Meko REST URL and optional Bearer token, and click **`Apply & Ping`**. If the remote Meko server is temporarily unreachable, ChronoMesh seamlessly falls back to local deterministic SQLite storage without losing writes.

### Option C: MCP Integration (Claude Code, Cursor, Codex)
Copy `meko_mcp_config.example.json` into your MCP client configuration to expose all 8 ChronoMesh + Meko tools over stdio (`datapack_list`, `datapack_create`, `memory_add`, `memory_search`, `memory_promote`, `context_pack_build`, `contradiction_list`, `audit_verify`), or point your HTTP MCP client at `http://127.0.0.1:8787/mcp`.

---

## Project Layout

```text
├── chronomesh/
│   ├── models.py            # Datapack, MemoryItem, ContradictionRecord, GraphEdge, DecisionTrace
│   ├── vectorizer.py        # 384-dim deterministic multi-gram/synonym L2 embedding engine
│   ├── decay.py             # Ebbinghaus retention & spaced-repetition stability reinforcement
│   ├── contradiction.py     # Dual-layer structured + semantic/numeric contradiction resolver
│   ├── store.py             # SQLite + FTS5 + BM25 + Vector Hybrid Engine + SHA-256 Audit Chain
│   ├── meko_adapter.py      # Pluggable Live Meko HTTP /api/v1 + Offline Deterministic adapter
│   ├── mcp_server.py        # JSON-RPC 2.0 MCP server (stdio + HTTP /mcp)
│   ├── demo_scenarios.py    # 4-agent, 6-session FinCore ADLC replay scenario
│   ├── benchmark.py         # Baseline vs BM25-only vs ChronoMesh quantitative evaluator
│   ├── server.py            # Zero-dependency ThreadingHTTPServer (API + Web UI + /mcp)
│   ├── cli.py               # CLI entrypoint (serve, demo, benchmark, mcp)
│   └── web/                 # Self-contained dark dashboard (index.html, styles.css, app.js)
├── tests/
│   └── test_chronomesh.py   # 28 automated tests (0 failures)
├── run_demo.py              # One-command launcher
├── meko_mcp_config.example.json
├── benchmark_results.json
├── SUBMISSION_PACK_2027.md  # Complete ContextCon submission pitch & demo script
└── LICENSE                  # MIT
```

## License

MIT License — see [LICENSE](LICENSE).

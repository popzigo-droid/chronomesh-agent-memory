"""Realistic 4-agent, 6-session engineering scenario for live demo & replay.

Demonstrates all three high-impact ContextCon themes simultaneously:
  1. Coding Agents (Claude Code, Cursor, Codex, SRE Responder sharing one Meko datapack)
  2. Token Efficiency (focused context packs saving >75% tokens vs full-history replay)
  3. Auditability & Contradiction Resolution (temporal fact superseding + SHA-256 chain)
"""

from __future__ import annotations

import time
from typing import Any, Dict, List

from .models import MemoryType
from .store import ChronoMeshStore

DEMO_DATAPACK_ID = "dp-fincore-adlc"

# Each step occurs across a realistic 18-day engineering timeline
REPLAY_SESSIONS: List[Dict[str, Any]] = [
    {
        "session_id": "S1-Architecture-Kickoff",
        "day_offset": -18,
        "agent_id": "claude-architect",
        "title": "Session 1: Initial Architecture & ADR Baseline",
        "summary": "Claude-Architect establishes initial service boundaries, caching, auth, and latency targets.",
        "memories": [
            {
                "content": "ADR-001: Session cache backend is Redis 7 standalone cluster deployed in eu-central-1.",
                "memory_type": MemoryType.SHARED.value,
                "fact_key": "infra.cache_backend",
                "fact_value": "redis-7-standalone",
                "importance": 0.90,
                "tags": ["adr", "cache", "redis", "architecture"],
            },
            {
                "content": "ADR-002: Primary transactional ledger database uses YugabyteDB distributed SQL with RF=3.",
                "memory_type": MemoryType.SHARED.value,
                "fact_key": "infra.primary_db",
                "fact_value": "yugabytedb-rf3",
                "importance": 0.96,
                "tags": ["adr", "database", "yugabytedb", "ledger"],
            },
            {
                "content": "ADR-003: Public API gateway rate limit is set to 120 req/min per tenant API key.",
                "memory_type": MemoryType.SEMANTIC.value,
                "fact_key": "api.rate_limit",
                "fact_value": "120 req/min",
                "importance": 0.84,
                "tags": ["api", "ratelimit", "gateway"],
            },
            {
                "content": "ADR-004: Authentication uses HS256 symmetric JWT tokens signed by shared gateway secret.",
                "memory_type": MemoryType.SHARED.value,
                "fact_key": "security.jwt_alg",
                "fact_value": "hs256-symmetric",
                "importance": 0.88,
                "tags": ["security", "auth", "jwt"],
            },
            {
                "content": "Working note: Evaluate temporary CSV export script for sandbox synthetic test fixtures.",
                "memory_type": MemoryType.WORKING.value,
                "fact_key": None,
                "fact_value": None,
                "importance": 0.35,
                "tags": ["scratch", "csv", "sandbox"],
            },
        ],
        "decision_query": "What database and cache backend should we provision for FinCore?",
    },
    {
        "session_id": "S2-Backend-Implementation",
        "day_offset": -14,
        "agent_id": "cursor-backend",
        "title": "Session 2: Cursor-Backend Implements Payment API",
        "summary": "Cursor inherits ADRs from Meko datapack without re-reading raw transcripts and adds idempotency & retry procedures.",
        "memories": [
            {
                "content": "Procedure: All POST /v2/transfers handlers must require an Idempotency-Key header stored in YugabyteDB for 24h.",
                "memory_type": MemoryType.PROCEDURAL.value,
                "fact_key": "api.idempotency_policy",
                "fact_value": "mandatory-24h-yugabytedb",
                "importance": 0.94,
                "tags": ["payments", "idempotency", "procedural"],
            },
            {
                "content": "Webhook delivery retries use exponential backoff capped at 5 attempts with dead-letter queue alerts.",
                "memory_type": MemoryType.PROCEDURAL.value,
                "fact_key": "webhooks.retry_policy",
                "fact_value": "exp-backoff-5-dlq",
                "importance": 0.82,
                "tags": ["webhooks", "retries", "reliability"],
            },
            {
                "content": "Deployment region policy: Production workloads run single-region in eu-central-1 with nightly snapshots.",
                "memory_type": MemoryType.SEMANTIC.value,
                "fact_key": "infra.deploy_topology",
                "fact_value": "single-region-eu-central-1",
                "importance": 0.85,
                "tags": ["deployment", "region", "infra"],
            },
            {
                "content": "All synthetic test accounts must use prefix SYN-TEST-9900; real customer PII is strictly prohibited in dev.",
                "memory_type": MemoryType.SHARED.value,
                "fact_key": "compliance.synthetic_data",
                "fact_value": "syn-test-only-no-pii",
                "importance": 0.95,
                "tags": ["compliance", "privacy", "synthetic"],
            },
        ],
        "decision_query": "How should transfer API idempotency and synthetic test data be enforced?",
    },
    {
        "session_id": "S3-Security-Audit-Override",
        "day_offset": -9,
        "agent_id": "codex-secops",
        "title": "Session 3: Codex-SecOps Supersedes JWT & Cache Decisions",
        "summary": "Security audit finds symmetric JWT and standalone Redis non-compliant. ChronoMesh auto-supersedes ADR-001 and ADR-004.",
        "memories": [
            {
                "content": "SEC-ADR-011: HS256 symmetric JWT is prohibited. Authentication migrated to RS256 asymmetric keys rotated every 30 days via JWKS.",
                "memory_type": MemoryType.SHARED.value,
                "fact_key": "security.jwt_alg",
                "fact_value": "rs256-asymmetric-jwks",
                "importance": 0.98,
                "tags": ["security", "auth", "jwt", "audit"],
            },
            {
                "content": "SEC-ADR-012: Redis standalone cache is deprecated and removed. Session state migrated to YugabyteDB distributed tables with TLS 1.3.",
                "memory_type": MemoryType.SHARED.value,
                "fact_key": "infra.cache_backend",
                "fact_value": "yugabytedb-distributed-tls13",
                "importance": 0.97,
                "tags": ["security", "cache", "yugabytedb", "migration"],
            },
            {
                "content": "Audit logging requirement: Every privileged agent write must append a SHA-256 chained decision trace entry.",
                "memory_type": MemoryType.PROCEDURAL.value,
                "fact_key": "security.audit_chain",
                "fact_value": "sha256-chained-decision-trace",
                "importance": 0.95,
                "tags": ["audit", "compliance", "sha256"],
            },
        ],
        "decision_query": "What is the approved JWT authentication algorithm and session cache store?",
    },
    {
        "session_id": "S4-Load-Test-Tuning",
        "day_offset": -5,
        "agent_id": "sre-responder",
        "title": "Session 4: SRE Load Test Raises Rate Limit & Adds Multi-Region Failover",
        "summary": "Synthetic stress test at 50k TPS forces rate-limit upgrade and active-active multi-region deployment.",
        "memories": [
            {
                "content": "Perf tuning update: Public API gateway rate limit raised to 600 req/min per tenant with token-bucket burst of 1200.",
                "memory_type": MemoryType.SHARED.value,
                "fact_key": "api.rate_limit",
                "fact_value": "600 req/min burst 1200",
                "importance": 0.92,
                "tags": ["api", "ratelimit", "performance"],
            },
            {
                "content": "DR Upgrade: Deployment topology upgraded from single-region to active-active multi-region (eu-central-1 + eu-west-1) with RPO=0.",
                "memory_type": MemoryType.SHARED.value,
                "fact_key": "infra.deploy_topology",
                "fact_value": "active-active-eu-central-eu-west",
                "importance": 0.96,
                "tags": ["deployment", "region", "dr", "yugabytedb"],
            },
            {
                "content": "Incident playbook: If p99 transfer latency exceeds 180 ms for 3 consecutive minutes, shed non-critical analytics workers first.",
                "memory_type": MemoryType.PROCEDURAL.value,
                "fact_key": "sre.latency_playbook",
                "fact_value": "shed-analytics-above-180ms",
                "importance": 0.90,
                "tags": ["sre", "latency", "incident"],
            },
        ],
        "decision_query": "What are the current API rate limits and multi-region failover rules?",
    },
    {
        "session_id": "S5-LLM-Routing-Cost-Cut",
        "day_offset": -2,
        "agent_id": "claude-architect",
        "title": "Session 5: Token Efficiency & Agent Context Policy",
        "summary": "Team replaces raw prompt stuffing with ChronoMesh token-budgeted context packs to cut LLM spend by 80%.",
        "memories": [
            {
                "content": "Agent runtime policy: Context injection must use ChronoMesh top-k packs capped at 320 tokens; raw transcript stuffing is prohibited.",
                "memory_type": MemoryType.SHARED.value,
                "fact_key": "ai.context_policy",
                "fact_value": "chronomesh-320-token-pack",
                "importance": 0.95,
                "tags": ["tokens", "efficiency", "meko", "agents"],
            },
            {
                "content": "Embedding & retrieval standard: All offline CI pipelines run deterministic SQLite FTS5 + vector hybrid retrieval for zero-flake tests.",
                "memory_type": MemoryType.PROCEDURAL.value,
                "fact_key": "ci.retrieval_mode",
                "fact_value": "offline-deterministic-hybrid",
                "importance": 0.89,
                "tags": ["ci", "testing", "deterministic"],
            },
        ],
        "decision_query": "What is the token budget policy for cross-agent context passing?",
    },
    {
        "session_id": "S6-Release-Verification",
        "day_offset": 0,
        "agent_id": "cursor-backend",
        "title": "Session 6: Final Cross-Agent Pre-Release Verification",
        "summary": "A fresh Cursor session queries the shared Meko datapack and receives 100% current post-audit facts with zero stale Redis/HS256 leakage.",
        "memories": [
            {
                "content": "Release gate checklist passed: RS256 JWKS active, YugabyteDB session tables verified, 600 req/min rate limit live, SHA-256 audit chain valid.",
                "memory_type": MemoryType.EPISODIC.value,
                "fact_key": "release.v2_gate",
                "fact_value": "passed-all-checks",
                "importance": 0.93,
                "tags": ["release", "verification", "audit"],
            }
        ],
        "decision_query": "Summarize active auth, session cache, rate limit, and deployment topology before production release.",
    },
]


def seed_demo_scenario(
    store: ChronoMeshStore,
    *,
    datapack_id: str = DEMO_DATAPACK_ID,
    up_to_session: int = 6,
    now_ts: float | None = None,
) -> Dict[str, Any]:
    """Deterministically seed 1..6 sessions of the FinCore multi-agent scenario."""
    base_now = float(now_ts if now_ts is not None else time.time())
    # Clear existing demo datapack cleanly if re-seeding
    with store._lock:
        store._conn.execute("DELETE FROM datapacks WHERE datapack_id = ?", (datapack_id,))
        store._conn.execute("DELETE FROM memories_fts WHERE datapack_id = ?", (datapack_id,))
        store._conn.execute("DELETE FROM contradictions WHERE datapack_id = ?", (datapack_id,))
        store._conn.execute("DELETE FROM graph_edges WHERE datapack_id = ?", (datapack_id,))
        store._conn.execute("DELETE FROM decision_traces WHERE datapack_id = ?", (datapack_id,))
        store._conn.commit()

    store.create_datapack(
        name="FinCore Payments ADLC Shared Memory",
        description="4-agent shared Meko datapack spanning architecture, backend, security audit, and SRE load testing.",
        datapack_id=datapack_id,
        tags=["coding-agents", "token-efficiency", "auditability", "meko"],
        created_at=base_now - (20 * 86400.0),
    )

    sessions_to_run = REPLAY_SESSIONS[: max(1, min(len(REPLAY_SESSIONS), int(up_to_session)))]
    timeline_log: List[Dict[str, Any]] = []

    for s in sessions_to_run:
        s_ts = base_now + (float(s["day_offset"]) * 86400.0)
        added_ids: List[str] = []
        session_contradictions: List[Dict[str, Any]] = []

        for idx, m in enumerate(s["memories"]):
            item, cons = store.add_memory(
                datapack_id=datapack_id,
                content=m["content"],
                memory_type=m["memory_type"],
                agent_id=s["agent_id"],
                session_id=s["session_id"],
                fact_key=m.get("fact_key"),
                fact_value=m.get("fact_value"),
                importance=float(m.get("importance", 0.8)),
                tags=m.get("tags", []),
                created_at=s_ts + idx * 60.0,
            )
            added_ids.append(item.memory_id)
            session_contradictions.extend(c.to_dict() for c in cons)

        pack = store.build_context_pack(
            datapack_id=datapack_id,
            query=s["decision_query"],
            agent_id=s["agent_id"],
            session_id=s["session_id"],
            token_budget=260,
            top_k=5,
            now_ts=s_ts + 900.0,
        )

        timeline_log.append(
            {
                "session_id": s["session_id"],
                "title": s["title"],
                "agent_id": s["agent_id"],
                "day_offset": s["day_offset"],
                "summary": s["summary"],
                "memories_added": len(added_ids),
                "contradictions_resolved": len(session_contradictions),
                "contradiction_details": session_contradictions,
                "token_savings_pct": pack["token_savings_pct"],
                "prompt_tokens_used": pack["prompt_tokens_used"],
                "baseline_tokens_estimate": pack["baseline_tokens_estimate"],
            }
        )

    return {
        "datapack_id": datapack_id,
        "sessions_replayed": len(sessions_to_run),
        "total_sessions": len(REPLAY_SESSIONS),
        "timeline": timeline_log,
        "snapshot": store.get_graph_snapshot(datapack_id, now_ts=base_now),
    }

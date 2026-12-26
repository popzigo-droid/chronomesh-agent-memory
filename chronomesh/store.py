"""SQLite + FTS5 + BM25 + Vector Hybrid Memory Store for ChronoMesh.

Provides:
  - Multi-tenant Datapacks (Meko-compatible scoping)
  - 5 agent-native memory types (working, episodic, semantic, procedural, shared)
  - Hybrid FTS5 BM25 + L2-normalized vector cosine + Ebbinghaus temporal decay
  - Automatic temporal contradiction detection & fact superseding
  - Knowledge graph edges (SUPERSEDES, REINFORCES, DERIVED_FROM, SHARED_WITH)
  - Tamper-evident SHA-256 Decision Trace audit chain
  - Token-budgeted Context Pack compilation for cross-agent interoperability
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .contradiction import detect_contradictions, infer_fact_slot
from .decay import compute_retention, default_stability, reinforce_stability
from .models import (
    ContradictionRecord,
    Datapack,
    DecisionTrace,
    GraphEdge,
    MemoryItem,
    MemoryStatus,
    MemoryType,
    SearchHit,
)
from .vectorizer import cosine_similarity, embed_text, estimate_tokens, tokenize

_FTS_SAFE_RE = re.compile(r"[a-zA-Z0-9]+")


def _safe_fts_query(raw_query: str) -> str:
    """Convert arbitrary user text into a safe FTS5 OR-query with prefix boost."""
    raw_terms = _FTS_SAFE_RE.findall((raw_query or "").lower())
    stemmed = tokenize(raw_query)
    merged: List[str] = []
    seen = set()
    for t in raw_terms + stemmed:
        if len(t) >= 2 and t not in seen:
            seen.add(t)
            merged.append(t)
    if not merged:
        return ""
    # Use OR between terms so partial lexical matches still score in BM25
    parts = [f'"{t}"*' if len(t) >= 4 else f'"{t}"' for t in merged[:16]]
    return " OR ".join(parts)


class ChronoMeshStore:
    """Thread-safe local SQLite+FTS5 hybrid memory & audit engine."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.db_path = str(db_path)
        self._lock = threading.RLock()
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _init_schema(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.executescript(
                """
                PRAGMA journal_mode=WAL;
                PRAGMA foreign_keys=ON;

                CREATE TABLE IF NOT EXISTS datapacks (
                    datapack_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    description TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    tags_json TEXT NOT NULL,
                    metadata_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS memories (
                    memory_id TEXT PRIMARY KEY,
                    datapack_id TEXT NOT NULL,
                    content TEXT NOT NULL,
                    memory_type TEXT NOT NULL,
                    agent_id TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    fact_key TEXT,
                    fact_value TEXT,
                    importance REAL NOT NULL,
                    stability_days REAL NOT NULL,
                    access_count INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL,
                    last_accessed_at REAL NOT NULL,
                    status TEXT NOT NULL DEFAULT 'active',
                    superseded_by TEXT,
                    tags_json TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    vector_json TEXT NOT NULL,
                    FOREIGN KEY (datapack_id) REFERENCES datapacks(datapack_id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_mem_dp_status
                    ON memories(datapack_id, status);
                CREATE INDEX IF NOT EXISTS idx_mem_dp_key
                    ON memories(datapack_id, fact_key);

                CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
                    memory_id UNINDEXED,
                    datapack_id UNINDEXED,
                    content,
                    fact_key,
                    tags,
                    agent_id,
                    tokenize = 'porter unicode61'
                );

                CREATE TABLE IF NOT EXISTS contradictions (
                    contradiction_id TEXT PRIMARY KEY,
                    datapack_id TEXT NOT NULL,
                    old_memory_id TEXT NOT NULL,
                    new_memory_id TEXT NOT NULL,
                    fact_key TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    resolution TEXT NOT NULL,
                    detected_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS graph_edges (
                    edge_id TEXT PRIMARY KEY,
                    datapack_id TEXT NOT NULL,
                    source_id TEXT NOT NULL,
                    target_id TEXT NOT NULL,
                    relation TEXT NOT NULL,
                    weight REAL NOT NULL,
                    created_at REAL NOT NULL,
                    note TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS decision_traces (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    trace_id TEXT UNIQUE NOT NULL,
                    datapack_id TEXT NOT NULL,
                    agent_id TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    query TEXT NOT NULL,
                    retrieved_ids_json TEXT NOT NULL,
                    superseded_skipped INTEGER NOT NULL,
                    decision_summary TEXT NOT NULL,
                    prompt_tokens_used INTEGER NOT NULL,
                    baseline_tokens_estimate INTEGER NOT NULL,
                    token_savings_pct REAL NOT NULL,
                    created_at REAL NOT NULL,
                    prev_hash TEXT NOT NULL,
                    entry_hash TEXT NOT NULL
                );
                """
            )
            self._conn.commit()

    # ------------------------------------------------------------------
    # Datapacks
    # ------------------------------------------------------------------
    def create_datapack(
        self,
        name: str,
        description: str = "",
        *,
        datapack_id: Optional[str] = None,
        tags: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        created_at: Optional[float] = None,
    ) -> Datapack:
        dp_id = datapack_id or f"dp-{uuid.uuid4().hex[:10]}"
        ts = float(created_at if created_at is not None else time.time())
        dp = Datapack(
            datapack_id=dp_id,
            name=name,
            description=description,
            created_at=ts,
            tags=list(tags or []),
            metadata=dict(metadata or {}),
        )
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO datapacks
                    (datapack_id, name, description, created_at, tags_json, metadata_json)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    dp.datapack_id,
                    dp.name,
                    dp.description,
                    dp.created_at,
                    json.dumps(dp.tags),
                    json.dumps(dp.metadata),
                ),
            )
            self._conn.commit()
        return dp

    def ensure_datapack(self, datapack_id: str, name: Optional[str] = None) -> Datapack:
        existing = self.get_datapack(datapack_id)
        if existing:
            return existing
        return self.create_datapack(
            name=name or datapack_id,
            description="Auto-provisioned Meko-compatible datapack",
            datapack_id=datapack_id,
        )

    def get_datapack(self, datapack_id: str) -> Optional[Datapack]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM datapacks WHERE datapack_id = ?",
                (datapack_id,),
            ).fetchone()
        if not row:
            return None
        return Datapack(
            datapack_id=row["datapack_id"],
            name=row["name"],
            description=row["description"],
            created_at=row["created_at"],
            tags=json.loads(row["tags_json"]),
            metadata=json.loads(row["metadata_json"]),
        )

    def list_datapacks(self) -> List[Datapack]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM datapacks ORDER BY created_at ASC"
            ).fetchall()
        return [
            Datapack(
                datapack_id=r["datapack_id"],
                name=r["name"],
                description=r["description"],
                created_at=r["created_at"],
                tags=json.loads(r["tags_json"]),
                metadata=json.loads(r["metadata_json"]),
            )
            for r in rows
        ]

    # ------------------------------------------------------------------
    # Memories + Contradictions + Knowledge Graph
    # ------------------------------------------------------------------
    def _row_to_memory(self, row: sqlite3.Row, now_ts: Optional[float] = None) -> MemoryItem:
        now = float(now_ts if now_ts is not None else time.time())
        last_ts = float(row["last_accessed_at"] or row["created_at"])
        age_days = max(0.0, (now - last_ts) / 86400.0)
        retention = compute_retention(
            importance=float(row["importance"]),
            stability_days=float(row["stability_days"]),
            age_days=age_days,
            access_count=int(row["access_count"]),
            memory_type=str(row["memory_type"]),
        )
        return MemoryItem(
            memory_id=row["memory_id"],
            datapack_id=row["datapack_id"],
            content=row["content"],
            memory_type=row["memory_type"],
            agent_id=row["agent_id"],
            session_id=row["session_id"],
            fact_key=row["fact_key"],
            fact_value=row["fact_value"],
            importance=float(row["importance"]),
            stability_days=float(row["stability_days"]),
            access_count=int(row["access_count"]),
            created_at=float(row["created_at"]),
            last_accessed_at=last_ts,
            status=row["status"],
            superseded_by=row["superseded_by"],
            tags=json.loads(row["tags_json"]),
            metadata=json.loads(row["metadata_json"]),
            retention_score=round(retention, 4),
        )

    def add_memory(
        self,
        datapack_id: str,
        content: str,
        *,
        memory_type: str = MemoryType.SEMANTIC.value,
        agent_id: str = "agent-default",
        session_id: str = "session-1",
        fact_key: Optional[str] = None,
        fact_value: Optional[str] = None,
        importance: float = 0.78,
        stability_days: Optional[float] = None,
        tags: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        created_at: Optional[float] = None,
        memory_id: Optional[str] = None,
        resolve_contradictions: bool = True,
    ) -> Tuple[MemoryItem, List[ContradictionRecord]]:
        """Ingest a memory item, update FTS5 + vector index, and auto-resolve conflicts."""
        self.ensure_datapack(datapack_id)
        ts = float(created_at if created_at is not None else time.time())
        mem_id = memory_id or f"mem-{uuid.uuid4().hex[:10]}"
        tag_list = list(tags or [])
        meta_dict = dict(metadata or {})

        inferred_key, inferred_val = infer_fact_slot(content, fact_key, fact_value)
        final_key = fact_key.strip().lower() if fact_key else inferred_key
        final_val = fact_value if fact_value is not None else inferred_val

        vec = embed_text(content, tags=tag_list, fact_key=final_key)
        stab = float(stability_days if stability_days is not None else default_stability(memory_type))

        new_item = MemoryItem(
            memory_id=mem_id,
            datapack_id=datapack_id,
            content=content.strip(),
            memory_type=memory_type,
            agent_id=agent_id,
            session_id=session_id,
            fact_key=final_key,
            fact_value=final_val,
            importance=max(0.1, min(1.0, float(importance))),
            stability_days=stab,
            access_count=0,
            created_at=ts,
            last_accessed_at=ts,
            status=MemoryStatus.ACTIVE.value,
            superseded_by=None,
            tags=tag_list,
            metadata=meta_dict,
            retention_score=compute_retention(
                importance=importance,
                stability_days=stab,
                age_days=0.0,
                access_count=0,
                memory_type=memory_type,
            ),
        )

        contradictions_created: List[ContradictionRecord] = []

        with self._lock:
            # Fetch existing active memories for conflict & link detection
            existing_rows = self._conn.execute(
                "SELECT * FROM memories WHERE datapack_id = ? AND status = ?",
                (datapack_id, MemoryStatus.ACTIVE.value),
            ).fetchall()
            existing_pairs: List[Tuple[MemoryItem, List[float]]] = [
                (self._row_to_memory(r, now_ts=ts), json.loads(r["vector_json"]))
                for r in existing_rows
            ]

            # Persist the new memory first
            self._conn.execute(
                """
                INSERT INTO memories (
                    memory_id, datapack_id, content, memory_type, agent_id, session_id,
                    fact_key, fact_value, importance, stability_days, access_count,
                    created_at, last_accessed_at, status, superseded_by,
                    tags_json, metadata_json, vector_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    new_item.memory_id,
                    new_item.datapack_id,
                    new_item.content,
                    new_item.memory_type,
                    new_item.agent_id,
                    new_item.session_id,
                    new_item.fact_key,
                    new_item.fact_value,
                    new_item.importance,
                    new_item.stability_days,
                    new_item.access_count,
                    new_item.created_at,
                    new_item.last_accessed_at,
                    new_item.status,
                    new_item.superseded_by,
                    json.dumps(new_item.tags),
                    json.dumps(new_item.metadata),
                    json.dumps(vec),
                ),
            )
            self._conn.execute(
                """
                INSERT INTO memories_fts (memory_id, datapack_id, content, fact_key, tags, agent_id)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    new_item.memory_id,
                    new_item.datapack_id,
                    new_item.content,
                    new_item.fact_key or "",
                    " ".join(new_item.tags),
                    new_item.agent_id,
                ),
            )

            # Contradiction detection & temporal superseding
            superseded_ids = set()
            if resolve_contradictions and existing_pairs:
                matches = detect_contradictions(
                    new_content=new_item.content,
                    new_vector=vec,
                    new_fact_key=new_item.fact_key,
                    new_fact_value=new_item.fact_value,
                    existing_items=existing_pairs,
                )
                for cm in matches:
                    old_id = cm.old_memory.memory_id
                    superseded_ids.add(old_id)
                    self._conn.execute(
                        "UPDATE memories SET status = ?, superseded_by = ? WHERE memory_id = ?",
                        (MemoryStatus.SUPERSEDED.value, new_item.memory_id, old_id),
                    )
                    c_rec = ContradictionRecord(
                        contradiction_id=f"con-{uuid.uuid4().hex[:10]}",
                        datapack_id=datapack_id,
                        old_memory_id=old_id,
                        new_memory_id=new_item.memory_id,
                        fact_key=cm.fact_key,
                        reason=cm.reason,
                        confidence=cm.confidence,
                        resolution="SUPERSEDED_BY_NEWER_FACT",
                        detected_at=ts,
                    )
                    self._conn.execute(
                        """
                        INSERT INTO contradictions (
                            contradiction_id, datapack_id, old_memory_id, new_memory_id,
                            fact_key, reason, confidence, resolution, detected_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            c_rec.contradiction_id,
                            c_rec.datapack_id,
                            c_rec.old_memory_id,
                            c_rec.new_memory_id,
                            c_rec.fact_key,
                            c_rec.reason,
                            c_rec.confidence,
                            c_rec.resolution,
                            c_rec.detected_at,
                        ),
                    )
                    contradictions_created.append(c_rec)
                    self._insert_edge_unlocked(
                        datapack_id=datapack_id,
                        source_id=new_item.memory_id,
                        target_id=old_id,
                        relation="SUPERSEDES",
                        weight=cm.confidence,
                        created_at=ts,
                        note=cm.reason,
                    )

            # Link top related active memories in the knowledge graph (cross-agent continuity)
            related: List[Tuple[float, MemoryItem]] = []
            for old_mem, old_vec in existing_pairs:
                if old_mem.memory_id in superseded_ids:
                    continue
                sim = cosine_similarity(vec, old_vec)
                if sim >= 0.30:
                    related.append((sim, old_mem))
            related.sort(key=lambda x: x[0], reverse=True)
            for sim, rel_mem in related[:2]:
                relation = (
                    "SHARED_WITH"
                    if rel_mem.agent_id != new_item.agent_id
                    else "DERIVED_FROM"
                )
                self._insert_edge_unlocked(
                    datapack_id=datapack_id,
                    source_id=new_item.memory_id,
                    target_id=rel_mem.memory_id,
                    relation=relation,
                    weight=round(sim, 3),
                    created_at=ts,
                    note=f"Semantic link ({sim:.2f}) across {rel_mem.agent_id} -> {new_item.agent_id}",
                )

            self._conn.commit()

        return new_item, contradictions_created

    def _insert_edge_unlocked(
        self,
        *,
        datapack_id: str,
        source_id: str,
        target_id: str,
        relation: str,
        weight: float,
        created_at: float,
        note: str = "",
    ) -> GraphEdge:
        edge = GraphEdge(
            edge_id=f"edge-{uuid.uuid4().hex[:10]}",
            datapack_id=datapack_id,
            source_id=source_id,
            target_id=target_id,
            relation=relation,
            weight=float(weight),
            created_at=float(created_at),
            note=note,
        )
        self._conn.execute(
            """
            INSERT INTO graph_edges (
                edge_id, datapack_id, source_id, target_id, relation, weight, created_at, note
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                edge.edge_id,
                edge.datapack_id,
                edge.source_id,
                edge.target_id,
                edge.relation,
                edge.weight,
                edge.created_at,
                edge.note,
            ),
        )
        return edge

    def promote_memory(
        self,
        memory_id: str,
        *,
        target_type: str = MemoryType.SHARED.value,
        importance_boost: float = 0.12,
    ) -> Optional[MemoryItem]:
        """Promote a working/episodic memory into durable shared memory (Meko promote parity)."""
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM memories WHERE memory_id = ?", (memory_id,)
            ).fetchone()
            if not row:
                return None
            new_imp = min(1.0, float(row["importance"]) + importance_boost)
            new_stab = max(float(row["stability_days"]), default_stability(target_type))
            self._conn.execute(
                """
                UPDATE memories
                SET memory_type = ?, importance = ?, stability_days = ?
                WHERE memory_id = ?
                """,
                (target_type, new_imp, new_stab, memory_id),
            )
            self._conn.commit()
            updated = self._conn.execute(
                "SELECT * FROM memories WHERE memory_id = ?", (memory_id,)
            ).fetchone()
        return self._row_to_memory(updated)

    def get_memory(self, memory_id: str, *, now_ts: Optional[float] = None) -> Optional[MemoryItem]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM memories WHERE memory_id = ?", (memory_id,)
            ).fetchone()
        if not row:
            return None
        return self._row_to_memory(row, now_ts=now_ts)

    def list_memories(
        self,
        datapack_id: str,
        *,
        include_superseded: bool = True,
        memory_type: Optional[str] = None,
        session_id: Optional[str] = None,
        now_ts: Optional[float] = None,
    ) -> List[MemoryItem]:
        clauses = ["datapack_id = ?"]
        params: List[Any] = [datapack_id]
        if not include_superseded:
            clauses.append("status = ?")
            params.append(MemoryStatus.ACTIVE.value)
        if memory_type:
            clauses.append("memory_type = ?")
            params.append(memory_type)
        if session_id:
            clauses.append("session_id = ?")
            params.append(session_id)
        sql = f"SELECT * FROM memories WHERE {' AND '.join(clauses)} ORDER BY created_at ASC"
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        return [self._row_to_memory(r, now_ts=now_ts) for r in rows]

    def list_contradictions(self, datapack_id: str) -> List[ContradictionRecord]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM contradictions WHERE datapack_id = ? ORDER BY detected_at ASC",
                (datapack_id,),
            ).fetchall()
        return [
            ContradictionRecord(
                contradiction_id=r["contradiction_id"],
                datapack_id=r["datapack_id"],
                old_memory_id=r["old_memory_id"],
                new_memory_id=r["new_memory_id"],
                fact_key=r["fact_key"],
                reason=r["reason"],
                confidence=float(r["confidence"]),
                resolution=r["resolution"],
                detected_at=float(r["detected_at"]),
            )
            for r in rows
        ]

    def list_edges(self, datapack_id: str) -> List[GraphEdge]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM graph_edges WHERE datapack_id = ? ORDER BY created_at ASC",
                (datapack_id,),
            ).fetchall()
        return [
            GraphEdge(
                edge_id=r["edge_id"],
                datapack_id=r["datapack_id"],
                source_id=r["source_id"],
                target_id=r["target_id"],
                relation=r["relation"],
                weight=float(r["weight"]),
                created_at=float(r["created_at"]),
                note=r["note"],
            )
            for r in rows
        ]

    # ------------------------------------------------------------------
    # Hybrid FTS5 BM25 + Vector + Ebbinghaus Search
    # ------------------------------------------------------------------
    def search(
        self,
        datapack_id: str,
        query: str,
        *,
        top_k: int = 5,
        mode: str = "hybrid",  # hybrid | bm25_only | vector_only
        include_superseded: bool = False,
        memory_types: Optional[Sequence[str]] = None,
        now_ts: Optional[float] = None,
        reinforce_on_hit: bool = True,
    ) -> List[SearchHit]:
        """Run hybrid FTS5 BM25 + vector cosine + Ebbinghaus retention search."""
        now = float(now_ts if now_ts is not None else time.time())
        q_vec = embed_text(query)
        fts_expr = _safe_fts_query(query)

        with self._lock:
            # 1) FTS5 BM25 candidate scoring
            bm25_raw: Dict[str, float] = {}
            if fts_expr and mode in ("hybrid", "bm25_only"):
                try:
                    fts_rows = self._conn.execute(
                        """
                        SELECT memory_id, bm25(memories_fts, 1.0, 2.0, 1.2, 0.5) AS rank_score
                        FROM memories_fts
                        WHERE memories_fts MATCH ? AND datapack_id = ?
                        ORDER BY rank_score ASC
                        LIMIT 100
                        """,
                        (fts_expr, datapack_id),
                    ).fetchall()
                    # SQLite FTS5 bm25() returns negative values (more negative = better match)
                    for fr in fts_rows:
                        bm25_raw[fr["memory_id"]] = abs(float(fr["rank_score"]))
                except sqlite3.OperationalError:
                    bm25_raw = {}

            max_bm25 = max(bm25_raw.values()) if bm25_raw else 1.0

            # 2) Fetch candidate memories in datapack
            clauses = ["datapack_id = ?"]
            params: List[Any] = [datapack_id]
            if not include_superseded:
                clauses.append("status = ?")
                params.append(MemoryStatus.ACTIVE.value)
            if memory_types:
                placeholders = ",".join("?" for _ in memory_types)
                clauses.append(f"memory_type IN ({placeholders})")
                params.extend(memory_types)

            rows = self._conn.execute(
                f"SELECT * FROM memories WHERE {' AND '.join(clauses)}",
                params,
            ).fetchall()

            hits: List[SearchHit] = []
            for r in rows:
                mem = self._row_to_memory(r, now_ts=now)
                vec = json.loads(r["vector_json"])
                bm25_norm = (bm25_raw.get(mem.memory_id, 0.0) / max_bm25) if bm25_raw else 0.0
                vec_sim = cosine_similarity(q_vec, vec)
                ret = mem.retention_score

                if mode == "bm25_only":
                    final = bm25_norm
                elif mode == "vector_only":
                    final = vec_sim
                else:
                    # Hybrid fusion with lexical exact-match lift & Ebbinghaus temporal weighting
                    relevance = (0.48 * bm25_norm) + (0.52 * vec_sim)
                    # Gate retention so irrelevant high-retention facts do not outrank relevant hits
                    if relevance < 0.06:
                        final = relevance * 0.5
                    else:
                        final = (0.40 * bm25_norm) + (0.40 * vec_sim) + (0.20 * ret * min(1.0, relevance * 2.2))

                if mem.status == MemoryStatus.SUPERSEDED.value:
                    final *= 0.35

                if final > 0.01:
                    hits.append(
                        SearchHit(
                            memory=mem,
                            bm25_score=bm25_norm,
                            vector_score=vec_sim,
                            retention_score=ret,
                            final_score=final,
                            token_estimate=estimate_tokens(mem.content),
                        )
                    )

            hits.sort(key=lambda h: (h.final_score, h.memory.created_at), reverse=True)
            top_hits = hits[: max(1, int(top_k))]

            # 3) Spaced-repetition reinforcement on top retrieved active items
            if reinforce_on_hit and mode == "hybrid" and top_hits:
                for h in top_hits:
                    if h.memory.status != MemoryStatus.ACTIVE.value:
                        continue
                    new_count = h.memory.access_count + 1
                    new_stab = reinforce_stability(h.memory.stability_days, h.memory.importance)
                    self._conn.execute(
                        """
                        UPDATE memories
                        SET access_count = ?, stability_days = ?, last_accessed_at = ?
                        WHERE memory_id = ?
                        """,
                        (new_count, new_stab, now, h.memory.memory_id),
                    )
                    h.memory.access_count = new_count
                    h.memory.stability_days = new_stab
                    h.memory.last_accessed_at = now
                self._conn.commit()

        return top_hits

    # ------------------------------------------------------------------
    # Token-Budgeted Context Pack & Tamper-Evident Audit Chain
    # ------------------------------------------------------------------
    def build_context_pack(
        self,
        datapack_id: str,
        query: str,
        *,
        agent_id: str = "agent-default",
        session_id: str = "session-live",
        token_budget: int = 320,
        top_k: int = 6,
        decision_summary: str = "",
        record_trace: bool = True,
        now_ts: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Compile minimal high-signal context pack within token budget & log audit trace."""
        t0 = time.perf_counter()
        all_memories = self.list_memories(datapack_id, include_superseded=True, now_ts=now_ts)
        baseline_tokens = sum(estimate_tokens(m.content) for m in all_memories)
        superseded_count = sum(1 for m in all_memories if m.status == MemoryStatus.SUPERSEDED.value)

        hits = self.search(
            datapack_id,
            query,
            top_k=top_k,
            mode="hybrid",
            include_superseded=False,
            now_ts=now_ts,
            reinforce_on_hit=True,
        )

        selected: List[SearchHit] = []
        used_tokens = 0
        for h in hits:
            if selected and (used_tokens + h.token_estimate) > token_budget:
                continue
            selected.append(h)
            used_tokens += h.token_estimate

        savings_pct = (
            round(max(0.0, (1.0 - (used_tokens / baseline_tokens)) * 100.0), 2)
            if baseline_tokens > 0
            else 0.0
        )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        trace: Optional[DecisionTrace] = None
        if record_trace:
            summary = decision_summary or (
                f"Compiled {len(selected)} active memories ({used_tokens} tokens vs {baseline_tokens} baseline, "
                f"{savings_pct:.1f}% saved; {superseded_count} superseded facts filtered)"
            )
            trace = self.log_decision_trace(
                datapack_id=datapack_id,
                agent_id=agent_id,
                session_id=session_id,
                query=query,
                retrieved_memory_ids=[h.memory.memory_id for h in selected],
                superseded_skipped=superseded_count,
                decision_summary=summary,
                prompt_tokens_used=used_tokens,
                baseline_tokens_estimate=baseline_tokens,
                created_at=now_ts,
            )

        return {
            "datapack_id": datapack_id,
            "query": query,
            "agent_id": agent_id,
            "session_id": session_id,
            "latency_ms": latency_ms,
            "prompt_tokens_used": used_tokens,
            "baseline_tokens_estimate": baseline_tokens,
            "token_savings_pct": savings_pct,
            "superseded_filtered": superseded_count,
            "hits": [h.to_dict() for h in selected],
            "context_markdown": "\n".join(
                f"- [{h.memory.memory_type.upper()} | {h.memory.agent_id} | score={h.final_score:.2f}] {h.memory.content}"
                for h in selected
            ),
            "decision_trace": trace.to_dict() if trace else None,
        }

    def log_decision_trace(
        self,
        *,
        datapack_id: str,
        agent_id: str,
        session_id: str,
        query: str,
        retrieved_memory_ids: List[str],
        superseded_skipped: int,
        decision_summary: str,
        prompt_tokens_used: int,
        baseline_tokens_estimate: int,
        created_at: Optional[float] = None,
    ) -> DecisionTrace:
        ts = float(created_at if created_at is not None else time.time())
        trace_id = f"trc-{uuid.uuid4().hex[:10]}"
        savings_pct = (
            round(max(0.0, (1.0 - (prompt_tokens_used / baseline_tokens_estimate)) * 100.0), 2)
            if baseline_tokens_estimate > 0
            else 0.0
        )

        with self._lock:
            prev_row = self._conn.execute(
                "SELECT entry_hash FROM decision_traces WHERE datapack_id = ? ORDER BY seq DESC LIMIT 1",
                (datapack_id,),
            ).fetchone()
            prev_hash = prev_row["entry_hash"] if prev_row else ("0" * 64)

            payload = json.dumps(
                {
                    "trace_id": trace_id,
                    "datapack_id": datapack_id,
                    "agent_id": agent_id,
                    "session_id": session_id,
                    "query": query,
                    "retrieved_memory_ids": retrieved_memory_ids,
                    "superseded_skipped": superseded_skipped,
                    "decision_summary": decision_summary,
                    "prompt_tokens_used": prompt_tokens_used,
                    "baseline_tokens_estimate": baseline_tokens_estimate,
                    "created_at": round(ts, 6),
                    "prev_hash": prev_hash,
                },
                sort_keys=True,
                separators=(",", ":"),
            )
            entry_hash = hashlib.sha256(payload.encode("utf-8")).hexdigest()

            self._conn.execute(
                """
                INSERT INTO decision_traces (
                    trace_id, datapack_id, agent_id, session_id, query,
                    retrieved_ids_json, superseded_skipped, decision_summary,
                    prompt_tokens_used, baseline_tokens_estimate, token_savings_pct,
                    created_at, prev_hash, entry_hash
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    trace_id,
                    datapack_id,
                    agent_id,
                    session_id,
                    query,
                    json.dumps(retrieved_memory_ids),
                    int(superseded_skipped),
                    decision_summary,
                    int(prompt_tokens_used),
                    int(baseline_tokens_estimate),
                    savings_pct,
                    round(ts, 6),
                    prev_hash,
                    entry_hash,
                ),
            )
            self._conn.commit()

        return DecisionTrace(
            trace_id=trace_id,
            datapack_id=datapack_id,
            agent_id=agent_id,
            session_id=session_id,
            query=query,
            retrieved_memory_ids=list(retrieved_memory_ids),
            superseded_skipped=int(superseded_skipped),
            decision_summary=decision_summary,
            prompt_tokens_used=int(prompt_tokens_used),
            baseline_tokens_estimate=int(baseline_tokens_estimate),
            token_savings_pct=savings_pct,
            created_at=round(ts, 6),
            prev_hash=prev_hash,
            entry_hash=entry_hash,
        )

    def list_decision_traces(self, datapack_id: str) -> List[DecisionTrace]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM decision_traces WHERE datapack_id = ? ORDER BY seq ASC",
                (datapack_id,),
            ).fetchall()
        return [
            DecisionTrace(
                trace_id=r["trace_id"],
                datapack_id=r["datapack_id"],
                agent_id=r["agent_id"],
                session_id=r["session_id"],
                query=r["query"],
                retrieved_memory_ids=json.loads(r["retrieved_ids_json"]),
                superseded_skipped=int(r["superseded_skipped"]),
                decision_summary=r["decision_summary"],
                prompt_tokens_used=int(r["prompt_tokens_used"]),
                baseline_tokens_estimate=int(r["baseline_tokens_estimate"]),
                token_savings_pct=float(r["token_savings_pct"]),
                created_at=float(r["created_at"]),
                prev_hash=r["prev_hash"],
                entry_hash=r["entry_hash"],
            )
            for r in rows
        ]

    def verify_audit_chain(self, datapack_id: str) -> Dict[str, Any]:
        """Recompute SHA-256 chain over all decision traces to guarantee tamper-evidence."""
        traces = self.list_decision_traces(datapack_id)
        expected_prev = "0" * 64
        for idx, t in enumerate(traces):
            if t.prev_hash != expected_prev:
                return {
                    "valid": False,
                    "count": len(traces),
                    "broken_at_index": idx,
                    "trace_id": t.trace_id,
                    "reason": "prev_hash mismatch",
                }
            payload = json.dumps(
                {
                    "trace_id": t.trace_id,
                    "datapack_id": t.datapack_id,
                    "agent_id": t.agent_id,
                    "session_id": t.session_id,
                    "query": t.query,
                    "retrieved_memory_ids": t.retrieved_memory_ids,
                    "superseded_skipped": t.superseded_skipped,
                    "decision_summary": t.decision_summary,
                    "prompt_tokens_used": t.prompt_tokens_used,
                    "baseline_tokens_estimate": t.baseline_tokens_estimate,
                    "created_at": round(t.created_at, 6),
                    "prev_hash": t.prev_hash,
                },
                sort_keys=True,
                separators=(",", ":"),
            )
            recomputed = hashlib.sha256(payload.encode("utf-8")).hexdigest()
            if recomputed != t.entry_hash:
                return {
                    "valid": False,
                    "count": len(traces),
                    "broken_at_index": idx,
                    "trace_id": t.trace_id,
                    "reason": "entry_hash tampered",
                }
            expected_prev = t.entry_hash
        return {
            "valid": True,
            "count": len(traces),
            "head_hash": expected_prev,
        }

    def get_graph_snapshot(self, datapack_id: str, *, now_ts: Optional[float] = None) -> Dict[str, Any]:
        memories = self.list_memories(datapack_id, include_superseded=True, now_ts=now_ts)
        edges = self.list_edges(datapack_id)
        contradictions = self.list_contradictions(datapack_id)
        traces = self.list_decision_traces(datapack_id)
        audit = self.verify_audit_chain(datapack_id)

        active_count = sum(1 for m in memories if m.status == MemoryStatus.ACTIVE.value)
        superseded_count = sum(1 for m in memories if m.status == MemoryStatus.SUPERSEDED.value)
        avg_savings = (
            round(sum(t.token_savings_pct for t in traces) / len(traces), 2)
            if traces
            else 0.0
        )

        return {
            "datapack_id": datapack_id,
            "stats": {
                "total_memories": len(memories),
                "active_memories": active_count,
                "superseded_memories": superseded_count,
                "contradictions_resolved": len(contradictions),
                "edges": len(edges),
                "decision_traces": len(traces),
                "avg_token_savings_pct": avg_savings,
                "audit_valid": audit["valid"],
                "audit_head_hash": audit.get("head_hash", ""),
            },
            "nodes": [m.to_dict() for m in memories],
            "edges": [e.to_dict() for e in edges],
            "contradictions": [c.to_dict() for c in contradictions],
            "traces": [t.to_dict() for t in traces],
            "audit": audit,
        }

"""Core data models for ChronoMesh multi-agent persistent memory."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


class MemoryType(str, Enum):
    """Aligns with Meko's 5 agent-native memory categories."""

    WORKING = "working"
    EPISODIC = "episodic"
    SEMANTIC = "semantic"
    PROCEDURAL = "procedural"
    SHARED = "shared"


class MemoryStatus(str, Enum):
    ACTIVE = "active"
    SUPERSEDED = "superseded"
    ARCHIVED = "archived"


@dataclass
class Datapack:
    datapack_id: str
    name: str
    description: str
    created_at: float
    tags: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class MemoryItem:
    memory_id: str
    datapack_id: str
    content: str
    memory_type: str = MemoryType.SEMANTIC.value
    agent_id: str = "system"
    session_id: str = "session-1"
    fact_key: Optional[str] = None
    fact_value: Optional[str] = None
    importance: float = 0.75
    stability_days: float = 14.0
    access_count: int = 0
    created_at: float = 0.0
    last_accessed_at: float = 0.0
    status: str = MemoryStatus.ACTIVE.value
    superseded_by: Optional[str] = None
    tags: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    retention_score: float = 1.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ContradictionRecord:
    contradiction_id: str
    datapack_id: str
    old_memory_id: str
    new_memory_id: str
    fact_key: str
    reason: str
    confidence: float
    resolution: str
    detected_at: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class GraphEdge:
    edge_id: str
    datapack_id: str
    source_id: str
    target_id: str
    relation: str  # SUPERSEDES | REINFORCES | DERIVED_FROM | SHARED_WITH
    weight: float
    created_at: float
    note: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class DecisionTrace:
    trace_id: str
    datapack_id: str
    agent_id: str
    session_id: str
    query: str
    retrieved_memory_ids: List[str]
    superseded_skipped: int
    decision_summary: str
    prompt_tokens_used: int
    baseline_tokens_estimate: int
    token_savings_pct: float
    created_at: float
    prev_hash: str
    entry_hash: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SearchHit:
    memory: MemoryItem
    bm25_score: float
    vector_score: float
    retention_score: float
    final_score: float
    token_estimate: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "memory": self.memory.to_dict(),
            "bm25_score": round(self.bm25_score, 4),
            "vector_score": round(self.vector_score, 4),
            "retention_score": round(self.retention_score, 4),
            "final_score": round(self.final_score, 4),
            "token_estimate": self.token_estimate,
        }

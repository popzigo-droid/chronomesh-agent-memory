"""Automatic temporal contradiction detection and fact superseding.

Detects conflicts between newly ingested agent memories and previously active
memories within the same Meko datapack using a two-layer strategy:
  1. Structured slot conflict (`fact_key` matches, normalized `fact_value` differs).
  2. Semantic/lexical conflict (high vector overlap + polarity/supersede cue or
     divergent quantitative/technology entities on the same architectural topic).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Tuple

from .models import MemoryItem, MemoryStatus
from .vectorizer import cosine_similarity, tokenize

_NEGATION_WORDS = frozenset(
    {
        "not",
        "never",
        "no",
        "disabled",
        "prohibited",
        "deprecated",
        "removed",
        "drop",
        "dropped",
        "avoid",
        "forbid",
        "ban",
    }
)

_SUPERSEDE_CUES = frozenset(
    {
        "replaced",
        "migrated",
        "switched",
        "changed",
        "updated",
        "superseded",
        "instead",
        "now",
        "override",
        "deprecation",
        "deprecated",
        "prohibited",
    }
)

_KV_PATTERNS = [
    re.compile(
        r"\b(database|cache|auth|authentication|queue|broker|framework|model|runtime|rate[_\s-]?limit|timeout|region|encryption|logging|deploy(?:ment)?)\s*(?:=|:|is|uses?|set to|migrated to|switched to|changed to)\s*([A-Za-z0-9][A-Za-z0-9\.\-_/ ]{1,36})",
        re.IGNORECASE,
    ),
]

_NUM_UNIT_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*(ms|s|sec|seconds|min|rpm|rps|req/min|req/s|gb|mb|%|days|hours)\b", re.IGNORECASE)


@dataclass
class ConflictMatch:
    old_memory: MemoryItem
    fact_key: str
    reason: str
    confidence: float


def infer_fact_slot(content: str, explicit_key: Optional[str], explicit_value: Optional[str]) -> Tuple[Optional[str], Optional[str]]:
    """Normalize explicit fact_key/fact_value or infer from structured prose."""
    if explicit_key:
        k = explicit_key.strip().lower().replace(" ", "_")
        v = (explicit_value or content).strip().lower()
        return k, v

    for pat in _KV_PATTERNS:
        m = pat.search(content or "")
        if m:
            raw_k = re.sub(r"[\s\-]+", "_", m.group(1).strip().lower())
            raw_v = m.group(2).strip().rstrip(".,;").lower()
            return f"inferred.{raw_k}", raw_v
    return None, None


def _has_negation(tokens: Sequence[str]) -> bool:
    return any(t in _NEGATION_WORDS for t in tokens)


def _has_supersede_cue(tokens: Sequence[str]) -> bool:
    return any(t in _SUPERSEDE_CUES for t in tokens)


def _extract_numeric_claims(text: str) -> List[Tuple[str, str]]:
    return [(num, unit.lower()) for num, unit in _NUM_UNIT_RE.findall(text or "")]


def detect_contradictions(
    *,
    new_content: str,
    new_vector: Sequence[float],
    new_fact_key: Optional[str],
    new_fact_value: Optional[str],
    existing_items: Iterable[Tuple[MemoryItem, Sequence[float]]],
) -> List[ConflictMatch]:
    """Return active memories contradicted by the incoming memory."""
    inferred_key, inferred_val = infer_fact_slot(new_content, new_fact_key, new_fact_value)
    new_tokens = tokenize(new_content)
    new_neg = _has_negation(new_tokens)
    new_cue = _has_supersede_cue(new_tokens)
    new_nums = _extract_numeric_claims(new_content)
    new_norm_text = " ".join(new_tokens)

    conflicts: List[ConflictMatch] = []

    for old_item, old_vec in existing_items:
        if old_item.status != MemoryStatus.ACTIVE.value:
            continue

        old_key, old_val = infer_fact_slot(old_item.content, old_item.fact_key, old_item.fact_value)
        old_tokens = tokenize(old_item.content)
        old_norm_text = " ".join(old_tokens)

        # Identical restated fact is reinforcement, not a contradiction.
        if old_norm_text == new_norm_text:
            continue

        # Layer 1: Exact fact_key match with different value
        if inferred_key and old_key and inferred_key == old_key:
            val_a = (old_val or "").strip().lower()
            val_b = (inferred_val or "").strip().lower()
            if val_a != val_b:
                conflicts.append(
                    ConflictMatch(
                        old_memory=old_item,
                        fact_key=inferred_key,
                        reason=f"Structured fact_key '{inferred_key}' changed from '{old_item.fact_value or old_val}' to '{new_fact_value or inferred_val}'",
                        confidence=0.97,
                    )
                )
                continue

        # Layer 2: High semantic similarity + contradiction signal
        sim = cosine_similarity(new_vector, old_vec)
        if sim < 0.38:
            continue

        old_neg = _has_negation(old_tokens)
        old_nums = _extract_numeric_claims(old_item.content)

        # 2a. Explicit polarity flip (e.g., "use Redis" vs "Redis is prohibited/disabled")
        if new_neg != old_neg and sim >= 0.42:
            conflicts.append(
                ConflictMatch(
                    old_memory=old_item,
                    fact_key=inferred_key or old_key or "semantic.polarity",
                    reason=f"Polarity flip detected (cosine={sim:.2f}) between active memory and new constraint",
                    confidence=round(min(0.95, 0.65 + 0.35 * sim), 3),
                )
            )
            continue

        # 2b. Superseding/migration cue on overlapping topic
        if new_cue and sim >= 0.44:
            conflicts.append(
                ConflictMatch(
                    old_memory=old_item,
                    fact_key=inferred_key or old_key or "semantic.supersede",
                    reason=f"Temporal superseding cue detected on shared topic (cosine={sim:.2f})",
                    confidence=round(min(0.94, 0.62 + 0.35 * sim), 3),
                )
            )
            continue

        # 2c. Quantitative parameter change on same unit (e.g., 100 rpm -> 600 rpm)
        if new_nums and old_nums and sim >= 0.45:
            old_by_unit = {u: n for n, u in old_nums}
            for n_val, u in new_nums:
                if u in old_by_unit and old_by_unit[u] != n_val:
                    conflicts.append(
                        ConflictMatch(
                            old_memory=old_item,
                            fact_key=inferred_key or old_key or f"numeric.{u}",
                            reason=f"Quantitative parameter changed ({old_by_unit[u]}{u} -> {n_val}{u}, cosine={sim:.2f})",
                            confidence=round(min(0.93, 0.64 + 0.30 * sim), 3),
                        )
                    )
                    break

    return conflicts

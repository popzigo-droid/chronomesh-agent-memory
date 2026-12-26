"""Ebbinghaus temporal memory decay & spaced-repetition reinforcement."""

from __future__ import annotations

import math

from .models import MemoryType

# Baseline half-life/stability defaults (in days) per Meko memory category.
DEFAULT_STABILITY_BY_TYPE = {
    MemoryType.WORKING.value: 2.0,
    MemoryType.EPISODIC.value: 10.0,
    MemoryType.SEMANTIC.value: 30.0,
    MemoryType.PROCEDURAL.value: 45.0,
    MemoryType.SHARED.value: 60.0,
}

# Decay rate multiplier per memory type (working memory fades fastest).
DECAY_LAMBDA_BY_TYPE = {
    MemoryType.WORKING.value: 0.42,
    MemoryType.EPISODIC.value: 0.18,
    MemoryType.SEMANTIC.value: 0.08,
    MemoryType.PROCEDURAL.value: 0.06,
    MemoryType.SHARED.value: 0.05,
}


def default_stability(memory_type: str) -> float:
    return DEFAULT_STABILITY_BY_TYPE.get(memory_type, 14.0)


def compute_retention(
    *,
    importance: float,
    stability_days: float,
    age_days: float,
    access_count: int = 0,
    memory_type: str = MemoryType.SEMANTIC.value,
) -> float:
    """Compute Ebbinghaus retention score in [0.05, 1.0].

    Formula:
        effective_stability = max(0.5, stability_days * (1 + 0.35 * ln(1 + access_count)))
        decay = exp(-lambda_type * max(0.0, age_days) / effective_stability)
        retention = clamp(0.15 * importance + 0.85 * importance * decay, 0.05, 1.0)
    """
    imp = max(0.1, min(1.0, float(importance)))
    age = max(0.0, float(age_days))
    base_stab = max(0.5, float(stability_days))
    reinforcement = 1.0 + 0.35 * math.log1p(max(0, int(access_count)))
    eff_stability = base_stab * reinforcement
    lam = DECAY_LAMBDA_BY_TYPE.get(memory_type, 0.12)
    raw_decay = math.exp(-lam * age / eff_stability)
    score = (0.15 * imp) + (0.85 * imp * raw_decay)
    return max(0.05, min(1.0, score))


def reinforce_stability(current_stability_days: float, importance: float) -> float:
    """Spaced-repetition boost when an agent retrieves & reuses a memory."""
    boost_factor = 1.18 + 0.12 * max(0.0, min(1.0, importance))
    return min(365.0, round(max(0.5, current_stability_days) * boost_factor, 3))

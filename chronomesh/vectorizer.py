"""Deterministic zero-dependency hybrid semantic vectorizer.

Combines word unigrams, word bigrams, lightweight suffix stemming, and
character trigrams into a signed L2-normalized feature-hashed embedding
vector (dim=384). Runs purely on Python stdlib with sub-millisecond latency
and 100% deterministic output across platforms.
"""

from __future__ import annotations

import hashlib
import math
import re
from typing import Dict, Iterable, List, Sequence, Tuple

VECTOR_DIM = 384

_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_\-\./]*")

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "have",
        "in",
        "into",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "our",
        "that",
        "the",
        "their",
        "this",
        "to",
        "was",
        "we",
        "were",
        "will",
        "with",
    }
)

# Domain synonym clusters so lexical variation still produces high cosine similarity.
_SYNONYM_CANONICAL: Dict[str, str] = {
    "db": "database",
    "postgres": "postgresql",
    "pg": "postgresql",
    "yb": "yugabytedb",
    "yugabyte": "yugabytedb",
    "auth": "authentication",
    "authn": "authentication",
    "jwt": "token",
    "oauth2": "oauth",
    "k8s": "kubernetes",
    "cache": "caching",
    "caching": "caching",
    "redis": "redis",
    "rate": "ratelimit",
    "throttling": "ratelimit",
    "throttle": "ratelimit",
    "latencies": "latency",
    "ms": "latency",
    "sec": "security",
    "tls": "encryption",
    "ssl": "encryption",
    "pii": "privacy",
    "gdpr": "compliance",
    "hipaa": "compliance",
    "deprecate": "deprecated",
    "deprecated": "deprecated",
    "replace": "replaced",
    "replaced": "replaced",
    "migrate": "migrated",
    "migrated": "migrated",
    "forbidden": "prohibited",
    "banned": "prohibited",
    "prohibit": "prohibited",
    "disallow": "prohibited",
    "disable": "disabled",
    "disabled": "disabled",
}


def estimate_tokens(text: str) -> int:
    """Fast, conservative BPE-like token count approximation (~3.7 chars/token)."""
    if not text:
        return 0
    words = text.split()
    char_est = int(math.ceil(len(text) / 3.7))
    word_est = int(math.ceil(len(words) * 1.32))
    return max(1, (char_est + word_est) // 2)


def _stem(tok: str) -> str:
    if tok in _SYNONYM_CANONICAL:
        return _SYNONYM_CANONICAL[tok]
    if len(tok) > 5:
        for suffix in ("ings", "ing", "tion", "ment", "ness", "ied", "ies", "ed", "es", "s"):
            if tok.endswith(suffix) and len(tok) - len(suffix) >= 3:
                base = tok[: -len(suffix)]
                return _SYNONYM_CANONICAL.get(base, base)
    return tok


def tokenize(text: str) -> List[str]:
    raw = _TOKEN_RE.findall((text or "").lower())
    out: List[str] = []
    for tok in raw:
        if tok in _STOPWORDS:
            continue
        out.append(_stem(tok))
    return out


def _hash_feature(feature: str, dim: int = VECTOR_DIM) -> Tuple[int, float]:
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
    val = int.from_bytes(digest, "little")
    bucket = val % dim
    sign = 1.0 if ((val >> 32) & 1) == 0 else -1.0
    return bucket, sign


def embed_text(
    text: str,
    *,
    tags: Iterable[str] = (),
    fact_key: str | None = None,
    dim: int = VECTOR_DIM,
) -> List[float]:
    """Compute a deterministic signed-hashed dense unit vector for text."""
    vec = [0.0] * dim
    tokens = tokenize(text)

    if fact_key:
        for fk_tok in tokenize(fact_key.replace(".", " ")):
            idx, sign = _hash_feature(f"fk:{fk_tok}", dim)
            vec[idx] += sign * 2.2

    for tag in tags:
        for t_tok in tokenize(tag):
            idx, sign = _hash_feature(f"tag:{t_tok}", dim)
            vec[idx] += sign * 1.6

    # Word unigrams (sublinear TF weighting)
    counts: Dict[str, int] = {}
    for tok in tokens:
        counts[tok] = counts.get(tok, 0) + 1

    for tok, cnt in counts.items():
        w = 1.0 + math.log(cnt)
        idx, sign = _hash_feature(f"w:{tok}", dim)
        vec[idx] += sign * w * 1.5
        # Character 3-grams give typo & morphology tolerance
        if len(tok) >= 4:
            padded = f"^{tok}$"
            for i in range(len(padded) - 2):
                cg = padded[i : i + 3]
                c_idx, c_sign = _hash_feature(f"c3:{cg}", dim)
                vec[c_idx] += c_sign * 0.25

    # Word bigrams capture phrase semantics
    for i in range(len(tokens) - 1):
        bg = f"{tokens[i]}_{tokens[i + 1]}"
        idx, sign = _hash_feature(f"bg:{bg}", dim)
        vec[idx] += sign * 1.15

    norm = math.sqrt(sum(v * v for v in vec))
    if norm > 1e-12:
        inv = 1.0 / norm
        vec = [v * inv for v in vec]
    return vec


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Cosine similarity in [0.0, 1.0] for unit-normalized vectors."""
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    # Map [-1, 1] dot product smoothly; clamp negative interference to 0
    return max(0.0, min(1.0, dot))

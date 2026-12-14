"""Deterministic integer token quotas shared by input and output plans."""

from __future__ import annotations

import random
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction


def quotas(total: int, weights: Mapping[int, float]) -> dict[int, int]:
    if not weights or any(type(k) is not int or k <= 0 for k in weights):
        raise ValueError("token buckets must have positive integer keys")
    if any(type(w) not in (float, int) for w in weights.values()):
        raise ValueError("weights must be numeric")
    shares = {k: Fraction(str(w)) for k, w in sorted(weights.items())}
    if min(shares.values()) <= 0 or sum(shares.values()) != 1:
        raise ValueError("weights must be positive and sum to one")
    counts = {k: int(w * total) for k, w in shares.items()}
    rank = sorted(shares, key=lambda k: (counts[k] - shares[k] * total, k))
    for k in rank[: total - sum(counts.values())]:
        counts[k] += 1
    return counts


def weighted_tokens(total: int, weights: Mapping[int, float], seed: str) -> list[int]:
    values = [k for k, count in quotas(total, weights).items() for _ in range(count)]
    random.Random(seed).shuffle(values)
    return values


@dataclass(frozen=True, slots=True)
class OutputPlan:
    caps: tuple[int, ...]
    weights: tuple[float, ...] | None = None
    seed: int = 42

    def __post_init__(self):
        if not self.caps or any(type(k) is not int or k < 1 for k in self.caps):
            raise ValueError("output.caps must contain positive integers")
        if self.weights is not None:
            if len(set(self.caps)) != len(self.caps) or len(self.weights) != len(self.caps):
                raise ValueError("output buckets require distinct caps and one weight per cap")
            quotas(1, dict(zip(self.caps, self.weights, strict=True)))

    def resolve(self, n: int) -> list[int]:
        if self.weights is None:
            if len(self.caps) != n:
                raise ValueError("output sequence requires one cap per request")
            return list(self.caps)
        return weighted_tokens(
            n, dict(zip(self.caps, self.weights, strict=True)), f"output:{self.seed}"
        )


def budget_status(actual: int | None, cap: int, ignore_eos: bool) -> str:
    if actual is None:
        return "unknown"
    if ignore_eos:
        return "matched" if actual == cap else "mismatch"
    return "within_cap" if actual <= cap else "exceeded"

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass
from hashlib import blake2b
from typing import Protocol

from coco_benchmark.domain.workload import RequestSpec


@dataclass(frozen=True, slots=True)
class Replica:
    replica_id: str
    endpoint: str


class AffinityPolicy(Protocol):
    def select(self, request: RequestSpec, replicas: Sequence[Replica]) -> Replica: ...


def _require_replicas(replicas: Sequence[Replica]) -> None:
    if not replicas:
        raise ValueError("at least one replica is required")


class RandomPolicy:
    def __init__(self, seed: int) -> None:
        self._rng = random.Random(seed)

    def select(self, request: RequestSpec, replicas: Sequence[Replica]) -> Replica:
        _require_replicas(replicas)
        return self._rng.choice(replicas)


class RoundRobinPolicy:
    def __init__(self) -> None:
        self._next = 0

    def select(self, request: RequestSpec, replicas: Sequence[Replica]) -> Replica:
        _require_replicas(replicas)
        replica = replicas[self._next % len(replicas)]
        self._next += 1
        return replica


class StickyHashPolicy:
    def select(self, request: RequestSpec, replicas: Sequence[Replica]) -> Replica:
        _require_replicas(replicas)
        digest = blake2b(request.chain_id.encode("utf-8"), digest_size=8).digest()
        return replicas[int.from_bytes(digest, "big") % len(replicas)]

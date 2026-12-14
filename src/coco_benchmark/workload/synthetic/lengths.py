"""Plan lengths independently of arrivals and verify anchor prefixes after rendering."""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Mapping
from fractions import Fraction

from coco_benchmark.domain.budgets import weighted_tokens
from coco_benchmark.workload.tokenization import RequestTokenizer


def input_targets(config: Mapping, n: int, seed: int) -> list[int]:
    mode = config.get("mode", "fixed")
    allowed = {"mode", "tolerance_tokens"}
    if mode == "fixed":
        allowed.add("tokens")
        values = [config.get("tokens", 1024)] * n
    elif mode == "buckets":
        allowed.add("weights")
        if not isinstance(config.get("weights"), Mapping):
            raise ValueError("input.weights must map token counts to weights")
        values = weighted_tokens(n, config["weights"], f"length:{seed}")
    elif mode == "progressive":
        if "targets" in config:
            allowed.add("targets")
            values = config["targets"]
            if not isinstance(values, list) or len(values) != n:
                raise ValueError("input.targets must have one length per request")
        else:
            allowed.update({"start", "step"})
            start, step = config.get("start"), config.get("step")
            if type(start) is not int or type(step) is not int or step <= 0:
                raise ValueError("progressive input needs integer start and positive step")
            values = [start + i * step for i in range(n)]
    else:
        raise ValueError("input.mode must be fixed, buckets or progressive")
    if set(config) - allowed or any(type(v) is not int or v < 1 for v in values):
        raise ValueError("invalid input fields or token targets")
    if mode == "progressive" and values != sorted(values):
        raise ValueError("progressive targets must be nondecreasing")
    return values


def _allocate(
    count: int, sizes: Counter, limits: dict[int, int], minimum: dict[int, int] | None = None
) -> dict[int, int]:
    # Reserve one slot per active length, then fill the largest proportional deficit.
    result = minimum or dict.fromkeys(sizes, 1)
    if (
        count < sum(result.values())
        or count > sum(limits.values())
        or any(limits[k] < result[k] for k in sizes)
    ):
        raise ValueError("incompatible length, duplicate or prefix group quotas")
    if count == sum(limits.values()):
        return limits
    total = sum(sizes.values())
    for _ in range(count - sum(result.values())):
        k = max(
            (k for k in sizes if result[k] < limits[k]),
            key=lambda k: (sizes[k] * count - result[k] * total, -k),
        )
        result[k] += 1
    return result


def layout(targets: list[int], unique: int, groups: int, seed: int):
    sizes = Counter(targets)
    group_counts = (
        _allocate(groups, sizes, {k: v // 2 for k, v in sizes.items()})
        if groups
        else dict.fromkeys(sizes, 0)
    )
    counts = _allocate(
        unique, sizes, dict(sizes), {k: max(1, 2 * g) for k, g in group_counts.items()}
    )
    pools = {}
    group_ids = {}
    offset = group_offset = 0
    rng = random.Random(f"content:{seed}")
    for length, size in sorted(sizes.items()):
        slots = [offset + i % counts[length] for i in range(size)]
        rng.shuffle(slots)
        pools[length] = iter(slots)
        if groups:
            for i in range(counts[length]):
                group_ids[offset + i] = group_offset + i % group_counts[length]
        offset += counts[length]
        group_offset += group_counts[length]
    return [next(pools[length]) for length in targets], group_ids


def lcp(left: list[int], right: list[int]) -> int:
    for i, (a, b) in enumerate(zip(left, right, strict=False)):
        if a != b:
            return i
    return min(len(left), len(right))


def prefix_config(raw: Mapping) -> tuple[int, Fraction, int]:
    if not isinstance(raw, Mapping) or set(raw) - {
        "reference",
        "ratio",
        "groups",
        "tolerance_tokens",
    }:
        raise ValueError("invalid reuse.prefix fields")
    groups = raw.get("groups", 1)
    tolerance = raw.get("tolerance_tokens", 0)
    if type(raw.get("ratio")) not in (int, float):
        raise ValueError("prefix.ratio must be numeric")
    ratio = Fraction(str(raw["ratio"]))
    if (
        raw.get("reference", "anchor") != "anchor"
        or type(groups) is not int
        or groups <= 0
        or type(tolerance) is not int
        or tolerance < 0
        or not 0 <= ratio < 1
    ):
        raise ValueError("invalid prefix anchor, groups, ratio or tolerance")
    return groups, ratio, tolerance


def shared_context(
    group: int | str, target: int, tolerance: int, tokenizer: RequestTokenizer
) -> str:
    """Fit the divergence point, including chat-template and special tokens."""
    low, high = 0, 4 * target + 8
    while low <= high:
        n = (low + high) // 2
        text = f"Archive {group}:" + " context" * n + " "
        ids = [
            tokenizer.token_ids([{"role": "user", "content": text + branch + " Support"}], ())
            for branch in ("North", "South")
        ]
        actual = lcp(*ids)
        if abs(actual - target) <= tolerance:
            return text
        if actual < target:
            low = n + 1
        else:
            high = n - 1
    raise ValueError(f"prefix group {group}: cannot reach LCP {target} with this template")

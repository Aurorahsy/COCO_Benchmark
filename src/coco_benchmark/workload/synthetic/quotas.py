"""Exact offline sampling. Slot identifiers never stand in for real media hashes."""

from __future__ import annotations

import random
from collections.abc import Mapping
from fractions import Fraction
from typing import Any


def unique_count(total: int, ratio: Any, label: str) -> int:
    value = Fraction(str(ratio))
    count = total * (1 - value)
    if not 0 <= value < 1 or count.denominator != 1 or count < 1:
        raise ValueError(f"{label}: cannot achieve exact duplicate ratio {ratio} for {total} items")
    return int(count)


def plan_images(config: Mapping[str, Any]) -> dict[str, Any]:
    """Allocate distinct, disjoint ordered groups within each image-count bucket."""
    dataset = config.get("dataset", config)
    shape = dataset.get("shape", {})
    if not isinstance(shape, Mapping) or shape.get("mode") != "single":
        raise ValueError("image planning requires shape.mode=single")
    total = shape.get("requests")
    if type(total) is not int or total <= 0:
        raise ValueError("shape.requests must be a positive integer")
    images = dataset.get("images")
    if not isinstance(images, Mapping):
        raise TypeError("images configuration is required")
    if set(images) - {"count_weights", "request_ratio", "reuse"}:
        raise ValueError("plan-images supports only request_ratio, count_weights and reuse")
    weights = images.get("count_weights")
    if not isinstance(weights, Mapping) or not weights:
        raise ValueError("images.count_weights is required")
    if any(type(k) is not int or k < 1 for k in weights):
        raise ValueError("image counts must be positive integers")
    use = Fraction(str(images.get("request_ratio", 1)))
    if not 0 < use <= 1 or (total * use).denominator != 1:
        raise ValueError("request_ratio must yield a positive whole number of requests")
    count = int(total * use)
    shares = {k: Fraction(str(w)) for k, w in weights.items()}
    if sum(shares.values()) != 1 or min(shares.values()) <= 0:
        raise ValueError("count_weights must be positive and sum to one")
    reuse = images.get("reuse", {})
    if not isinstance(reuse, Mapping) or reuse.get("strategy", "ordered_group") != "ordered_group":
        raise ValueError("only ordered_group image reuse is supported")
    if set(reuse) - {"strategy", "strict", "image_ratio", "group_ratio"}:
        raise ValueError("unsupported image reuse setting")
    if reuse.get("strict", True) is not True:
        raise ValueError("image planning requires exact quotas")
    ratio = reuse.get("image_ratio", 0)
    if Fraction(str(reuse.get("group_ratio", ratio))) != Fraction(str(ratio)):
        raise ValueError("disjoint groups require the same image and group ratios")
    rng = random.Random(int(dataset.get("seed", 42)))
    buckets = []
    assignments: list[tuple[int, ...]] = [()] * (total - count)
    next_id = 0
    groups = 0
    for k, share in sorted(shares.items()):
        if (count * share).denominator != 1:
            raise ValueError(f"count_weights cannot allocate whole requests for {k} images")
        n = int(count * share)
        unique = unique_count(n, ratio, f"bucket with {k} images")
        pool = [
            tuple(range(offset, offset + k)) for offset in range(next_id, next_id + unique * k, k)
        ]
        next_id += unique * k
        groups += unique
        assignments.extend(pool[i % unique] for i in range(n))
        buckets.append({"images_per_request": k, "requests": n, "unique_groups": unique})
    rng.shuffle(assignments)
    references = sum(map(len, assignments))
    return {
        "kind": "image_slot_plan",
        "media_verified": False,
        "requests": total,
        "image_requests": count,
        "image_references": references,
        "required_unique_images": next_id,
        "unique_groups": groups,
        "image_ratio": (references - next_id) / references,
        "group_ratio": (count - groups) / count,
        "buckets": buckets,
        "assignments": assignments,
    }

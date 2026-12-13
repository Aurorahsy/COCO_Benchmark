"""Construct deterministic, independent single-turn QA records offline."""

from __future__ import annotations

import math
import random
from collections.abc import Mapping
from typing import Any

from coco_benchmark.domain.common import content_hash
from coco_benchmark.workload.tokenization import RequestTokenizer

from .quotas import unique_count


def _fit_question(
    question: str, target: int, tolerance: int, tokenizer: RequestTokenizer
) -> tuple[list[dict[str, str]], int]:
    """Fit a bounded amount of optional context, checking the complete rendered prompt."""
    words = ["The", "archived", "logs", "provide", "background", "for", "this", "case."]
    messages = [{"role": "user", "content": question}]

    def measure(n: int) -> int:
        parts, tail = divmod(n, len(words))
        context = " ".join(words * parts + words[:tail])
        messages[0]["content"] = f"{question}\n{context}" if context else question
        return tokenizer.count_request(messages, ())

    low = 0
    high = max(1, target)
    base = measure(0)
    if abs(base - target) <= tolerance:
        return messages, base
    if base > target:
        raise ValueError(f"question needs {base} tokens, above target {target}")
    while high < 4 * target and measure(high) < target:
        high *= 2
    while low <= high:
        mid = (low + high) // 2
        actual = measure(mid)
        if abs(actual - target) <= tolerance:
            return messages, actual
        if actual < target:
            low = mid + 1
        else:
            high = mid - 1
    raise ValueError(f"cannot fit QA input to {target} tokens within tolerance {tolerance}")


def build_single(
    dataset: Mapping[str, Any], dataset_id: str, tokenizer: RequestTokenizer
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    shape = dataset["shape"]
    n = shape.get("requests")
    if type(n) is not int or n < 1:
        raise ValueError("shape.requests must be a positive integer")
    if dataset.get("content", {"qa": 1}) != {"qa": 1}:
        raise ValueError("single currently supports only pure QA")
    if set(dataset) - {
        "shape",
        "id",
        "seed",
        "tokenization",
        "input",
        "content",
        "reuse",
        "timing",
    }:
        raise ValueError("unsupported single-turn dataset field")
    length = dataset.get("input", {})
    if length.get("mode", "fixed") != "fixed":
        raise ValueError("single requires input.mode=fixed")
    target = length.get("tokens", 1024)
    tolerance = length.get("tolerance_tokens", 0)
    if type(target) is not int or target <= 0 or type(tolerance) is not int or tolerance < 0:
        raise ValueError("invalid input.tokens or tolerance_tokens")
    reuse = dataset.get("reuse", {})
    if set(reuse) - {"duplicate"}:
        raise ValueError("only reuse.duplicate is supported for single QA")
    duplicate = reuse.get("duplicate", {})
    if not isinstance(duplicate, Mapping):
        raise TypeError("reuse.duplicate must be a mapping")
    for section, allowed in (
        (shape, {"mode", "requests"}),
        (length, {"mode", "tokens", "tolerance_tokens"}),
        (duplicate, {"ratio", "scope", "draw"}),
        (dataset.get("timing", {}), {"mode", "requests_per_second"}),
    ):
        if set(section) - allowed:
            raise ValueError(f"unsupported single QA fields: {set(section) - allowed}")
    if (
        duplicate.get("scope", "dataset") != "dataset"
        or duplicate.get("draw", "uniform") != "uniform"
    ):
        raise ValueError("duplicate scope must be dataset and draw must be uniform")
    unique = unique_count(n, duplicate.get("ratio", 0), "QA")
    timing = dataset.get("timing", {})
    mode = timing.get("mode", "poisson")
    rate = float(timing.get("requests_per_second", 1))
    if mode not in {"steady", "poisson"} or not math.isfinite(rate) or rate <= 0:
        raise ValueError("expected steady or poisson timing with positive requests_per_second")
    seed = int(dataset.get("seed", 42))
    schedule = random.Random(f"timing:{seed}")
    order = [i % unique for i in range(n)]
    random.Random(f"content:{seed}").shuffle(order)
    pool = []
    for i in range(unique):
        question = (
            f"Support case {i + 1} had {i + 10} open tickets and resolved 3. "
            "How many tickets remain open?"
        )
        messages, actual = _fit_question(question, target, tolerance, tokenizer)
        pool.append(({"messages": messages}, actual))
    if len({content_hash(body) for body, _ in pool}) != unique:
        raise ValueError("unexpected duplicate QA body")
    records = []
    tokens = []
    offset = 0.0
    for index, slot in enumerate(order):
        body, actual = pool[slot]
        if mode == "poisson":
            offset += schedule.expovariate(rate) * 1000
        else:
            offset = index * 1000 / rate
        rid = f"qa-{index + 1:06d}"
        records.append(
            {
                "request_id": rid,
                "dataset_id": dataset_id,
                "chain_id": rid,
                "arrival_offset_ms": round(offset),
                "body": body,
                "workload_tags": {
                    "content_type": "qa",
                    "case_id": str(slot + 1),
                    "chain_depth": "1",
                },
            }
        )
        tokens.append(
            {
                "request_id": rid,
                "input_tokens": actual,
                "target_tokens": target,
                "incremental_tokens": actual,
                "tokenizer_fingerprint": tokenizer.fingerprint,
            }
        )
    return (
        records,
        tokens,
        {
            "shape": dict(shape),
            "unique_bodies": unique,
            "duplicate_ratio": (n - unique) / n,
            "timing": {"mode": mode, "requests_per_second": rate},
            "length": dict(length),
        },
    )

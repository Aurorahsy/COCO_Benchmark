"""Construct deterministic, independent single-turn QA records offline."""

from __future__ import annotations

import math
import random
from collections import Counter
from collections.abc import Mapping
from typing import Any

from coco_benchmark.domain.common import content_hash
from coco_benchmark.workload.tokenization import RequestTokenizer

from .lengths import input_targets, layout, lcp, prefix_config, shared_context
from .quotas import unique_count


def _fit_question(
    question: str, target: int, tolerance: int, tokenizer: RequestTokenizer, *, ending: str = ""
) -> tuple[list[dict[str, str]], int]:
    """Fit a bounded amount of optional context, checking the complete rendered prompt."""
    filler = ["The", "archived", "logs", "provide", "background", "for", "this", "case."]
    messages = [{"role": "user", "content": question}]

    def measure(n: int, words: list[str]) -> int:
        parts, tail = divmod(n, len(words))
        context = " ".join(words * parts + words[:tail])
        messages[0]["content"] = f"{question}\n{context}" if context else question
        if ending:
            messages[0]["content"] += "\n" + ending
        return tokenizer.count_request(messages, ())

    base = measure(0, filler)
    if abs(base - target) <= tolerance:
        return messages, base
    if base > target:
        raise ValueError(f"question needs {base} tokens, above target {target}")
    # Punctuation in the normal filler can jump over an exact token count.
    # Retry with a single repeatable word and still validate the full template.
    for words in (filler, ["context"]):
        low, high = 0, max(1, target - base)
        while high < 4 * target and measure(high, words) < target:
            high *= 2
        while low <= high:
            mid = (low + high) // 2
            actual = measure(mid, words)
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
    tolerance = length.get("tolerance_tokens", 0)
    if type(tolerance) is not int or tolerance < 0:
        raise ValueError("invalid input.tolerance_tokens")
    reuse = dataset.get("reuse", {})
    if set(reuse) - {"duplicate", "prefix"}:
        raise ValueError("unsupported reuse fields for single QA")
    groups, ratio, prefix_tolerance = (
        prefix_config(reuse["prefix"]) if "prefix" in reuse else (0, 0, 0)
    )
    duplicate = reuse.get("duplicate", {})
    if not isinstance(duplicate, Mapping):
        raise TypeError("reuse.duplicate must be a mapping")
    for section, allowed in (
        (shape, {"mode", "requests"}),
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
    targets = input_targets(length, n, seed)
    order, group_ids = layout(targets, unique, groups, seed)
    pool = {}
    anchors = {}
    records = []
    tokens = []
    offset = 0.0
    checked = shared = checked_tokens = 0
    for index, slot in enumerate(order):
        rid = f"qa-{index + 1:06d}"
        target = targets[index]
        duplicate_slot = slot in pool
        if not duplicate_slot:
            question = (
                f"Support case {slot + 1} had {slot + 10} open tickets and resolved 3. "
                "How many tickets remain open?"
            )
            info = {}
            if groups:
                group = group_ids[slot]
                if group not in anchors:
                    expected = round(target * ratio)
                    context = shared_context(group, expected, prefix_tolerance, tokenizer)
                    question = context + "North " + question
                else:
                    context, _, _ = anchors[group]
                    question = context + "South " + question
            try:
                messages, actual = _fit_question(question, target, tolerance, tokenizer)
            except ValueError as exc:
                raise ValueError(f"{rid} input.tokens={target}: {exc}") from exc
            body = {"messages": messages}
            ids = tokenizer.token_ids(messages, ())
            if len(ids) != actual:
                raise ValueError(f"{rid}: inconsistent tokenizer count")
            if groups:
                if group not in anchors:
                    anchors[group] = (context, rid, ids)
                    info = {"group": group, "anchor_id": rid, "lcp_tokens": None}
                else:
                    _, anchor_id, anchor_ids = anchors[group]
                    overlap = lcp(ids, anchor_ids)
                    expected = round(actual * ratio)
                    if abs(overlap - expected) > prefix_tolerance or overlap >= min(
                        len(anchor_ids), actual
                    ):
                        raise ValueError(f"{rid}: expected anchor LCP {expected}, got {overlap}")
                    info = {
                        "group": group,
                        "anchor_id": anchor_id,
                        "lcp_tokens": overlap,
                        "target_lcp_tokens": expected,
                        "prefix_ratio": overlap / actual,
                    }
                    checked += 1
                    shared += overlap
                    checked_tokens += actual
            info.update(body_hash=content_hash(body), token_hash=content_hash(ids))
            pool[slot] = body, actual, info, rid
        body, actual, info, original = pool[slot]
        evidence = dict(info)
        if duplicate_slot:
            evidence["duplicate_of"] = original
            if groups and original == info["anchor_id"]:
                evidence.update(lcp_tokens=actual, prefix_ratio=1.0)
        if mode == "poisson":
            offset += schedule.expovariate(rate) * 1000
        else:
            offset = index * 1000 / rate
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
                    "target_tokens": str(target),
                    **(
                        {"prefix_anchor": info["anchor_id"], "prefix_group": str(info["group"])}
                        if groups
                        else {}
                    ),
                },
            }
        )
        tokens.append(
            {
                "request_id": rid,
                **evidence,
                "input_tokens": actual,
                "target_tokens": target,
                "incremental_tokens": actual,
                "tokenizer_fingerprint": tokenizer.fingerprint,
            }
        )
    for field in ("body_hash", "token_hash"):
        if len({item[2][field] for item in pool.values()}) != unique:
            raise ValueError(f"unexpected duplicate QA {field}")
    return (
        records,
        tokens,
        {
            "shape": dict(shape),
            "unique_bodies": unique,
            "duplicate_ratio": (n - unique) / n,
            "timing": {"mode": mode, "requests_per_second": rate},
            "length": dict(length),
            "target_counts": dict(Counter(str(t) for t in targets)),
            **(
                {
                    "prefix": {
                        **reuse["prefix"],
                        "groups": groups,
                        "verified_unique_nonanchors": checked,
                        "group_token_ratio": shared / checked_tokens,
                    }
                }
                if groups
                else {}
            ),
        },
    )

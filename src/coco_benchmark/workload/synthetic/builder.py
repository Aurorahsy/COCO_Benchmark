from __future__ import annotations

import json
import math
import random
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from coco_benchmark.domain.chat import history_messages
from coco_benchmark.domain.common import content_hash
from coco_benchmark.workload.tokenization import RequestTokenizer, create_tokenizer

from .single import build_single

DEFAULT_SKILL = """Use the available tools only when necessary. Inspect inputs, call the
most relevant tool, validate its structured result, and explain the final answer concisely."""
DEFAULT_CONTEXT = (
    "The workspace contains a service, its configuration, operational notes, and prior "
    "decisions. Preserve existing behavior, trace assumptions to evidence, and validate changes."
)
DEFAULT_TOOL = {
    "name": "search_workspace",
    "description": "Search workspace files for text and return matching paths and excerpts.",
    "parameters": {
        "type": "object",
        "properties": {
            "query": {"type": "string"},
            "path": {"type": "string"},
            "max_results": {"type": "integer", "minimum": 1, "maximum": 100},
        },
        "required": ["query"],
        "additionalProperties": False,
    },
}


@dataclass(frozen=True, slots=True)
class DatasetBuildResult:
    dataset_id: str
    requests: int
    chains: int
    output_directory: str
    tokenizer_fingerprint: str
    production_grade_token_counts: bool


def load_build_config(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, Mapping):
        raise TypeError("dataset build config must be a mapping")
    config = dict(value)
    dataset = config.get("dataset", config)
    if not isinstance(dataset, Mapping):
        raise TypeError("dataset must be a mapping")
    tokenization = dataset.get("tokenization", {})
    if not isinstance(tokenization, Mapping):
        raise TypeError("dataset.tokenization must be a mapping")
    if isinstance(tokenization, dict) and tokenization.get("template_path"):
        tokenization["template_path"] = str(
            (path.parent / Path(tokenization["template_path"]).expanduser()).resolve()
        )
    if isinstance(tokenization, dict) and tokenization.get("model_path"):
        configured_path = Path(str(tokenization["model_path"])).expanduser()
        resolved = (
            configured_path if configured_path.is_absolute() else path.parent / configured_path
        )
        if not resolved.is_dir():
            raise ValueError(f"tokenization.model_path is not a directory: {configured_path}")
        tokenization["_resolved_model_path"] = str(resolved.resolve())
    return config


def _sample_target(rng: random.Random, length: Mapping[str, Any], turn: int) -> int:
    explicit = length.get("target_tokens")
    if explicit:
        values = [int(item) for item in explicit]
        return values[min(turn, len(values) - 1)]
    start = int(length.get("start_tokens", 1024))
    factor = float(length.get("growth_factor", 1.8))
    maximum = int(length.get("max_tokens", 200_000))
    jitter = float(length.get("jitter", 0.08))
    base = min(maximum, round(start * factor**turn))
    return max(1, round(base * rng.uniform(1 - jitter, 1 + jitter)))


def _next_chain_start_ms(rng: random.Random, current: float, rps: float) -> float:
    return current + rng.expovariate(rps) * 1000


def _think_time_ms(rng: random.Random, timing: Mapping[str, Any]) -> int:
    median = float(timing.get("think_time_median_ms", 2500))
    sigma = float(timing.get("think_time_sigma", 0.8))
    return round(rng.lognormvariate(math.log(median), sigma))


def build_dataset(config: Mapping[str, Any], output_directory: Path) -> DatasetBuildResult:
    return build_protocol_dataset(config, output_directory, "openai-chat", None)


def build_protocol_dataset(
    config: Mapping[str, Any],
    output_directory: Path,
    protocol: str,
    dataset_id: str | None,
) -> DatasetBuildResult:
    if protocol != "openai-chat":
        raise ValueError(f"unsupported dataset protocol: {protocol}")
    dataset = config.get("dataset", config)
    if not isinstance(dataset, Mapping):
        raise TypeError("dataset must be a mapping")
    actual_dataset_id = dataset_id or str(dataset.get("id", "synthetic-progressive"))
    for section in ("shape", "timing", "reuse", "input", "tokenization"):
        if section in dataset and not isinstance(dataset[section], Mapping):
            raise TypeError(f"dataset.{section} must be a mapping")
    if "images" in dataset:
        raise ValueError(
            "image datasets require visual token validation. Use plan-images for quotas"
        )
    mode = dataset.get("shape", {}).get("mode") if "shape" in dataset else "legacy"
    tokenizer = create_tokenizer(dataset.get("tokenization", {}))
    if mode == "single":
        records, token_records, details = build_single(dataset, actual_dataset_id, tokenizer)
    elif mode == "legacy":
        if any(k in dataset for k in ("reuse", "input", "content", "shape")):
            raise ValueError("set shape.mode=single for controlled QA")
        records, token_records, details = _build_chains(dataset, actual_dataset_id, tokenizer)
    else:
        raise ValueError("unsupported shape.mode, use single or legacy chains without shape")
    chain_count = len({record["chain_id"] for record in records})
    output_directory.mkdir(parents=True, exist_ok=True)
    requests_path = output_directory / "requests.jsonl"
    token_path = output_directory / "tokenization.jsonl"
    with requests_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    with token_path.open("w", encoding="utf-8") as handle:
        for record in token_records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    manifest = {
        "schema_version": "1.0",
        "dataset_id": actual_dataset_id,
        "protocol": protocol,
        "request_schema": f"{protocol}.body.v1",
        "created_at": datetime.now(UTC).isoformat(),
        "generator": "coco-benchmark.synthetic:v1",
        "seed": int(dataset.get("seed", 42)),
        "chains": chain_count,
        "requests": len(records),
        "content_hash": content_hash(records),
        "tokenization": {
            "fingerprint": tokenizer.fingerprint,
            "production_grade": tokenizer.production_grade,
            "includes_tools": any(row["body"].get("tools") for row in records),
        },
        **details,
        "files": {"requests": "requests.jsonl", "tokenization": "tokenization.jsonl"},
    }
    (output_directory / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return DatasetBuildResult(
        dataset_id=actual_dataset_id,
        requests=len(records),
        chains=chain_count,
        output_directory=str(output_directory.resolve()),
        tokenizer_fingerprint=tokenizer.fingerprint,
        production_grade_token_counts=tokenizer.production_grade,
    )


def _build_chains(
    dataset: Mapping[str, Any], dataset_id: str, tokenizer: RequestTokenizer
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    seed = int(dataset.get("seed", 42))
    chain_count = int(dataset.get("chains", 4))
    turns = int(dataset.get("turns_per_chain", 4))
    if chain_count <= 0 or turns <= 0:
        raise ValueError("chains and turns_per_chain must be positive")
    rng = random.Random(seed)
    length = dataset.get("length", {})
    timing = dataset.get("timing", {})
    if timing.get("mode", "poisson") != "poisson":
        raise ValueError("legacy chains support timing.mode=poisson only")
    rps = float(timing.get("chain_starts_per_second", 1.0))
    if rps <= 0:
        raise ValueError("chain_starts_per_second must be positive")
    assets = dataset.get("assets", {})
    skill = str(assets.get("skill", DEFAULT_SKILL))
    context = str(assets.get("context", DEFAULT_CONTEXT))
    tools = list(assets.get("tools", [DEFAULT_TOOL]))
    records: list[dict[str, Any]] = []
    token_records: list[dict[str, Any]] = []
    chain_start = 0.0
    for chain_index in range(chain_count):
        chain_start = _next_chain_start_ms(rng, chain_start, rps)
        chain_id = f"chain-{chain_index + 1:06d}"
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": f"Skill instructions:\n{skill}"},
            *history_messages(assets.get("history", [])),
            {"role": "user", "content": "Analyze the workspace task using the supplied context."},
        ]
        arrival = round(chain_start)
        previous_id: str | None = None
        previous_tokens = 0
        for turn in range(turns):
            request_id = f"{chain_id}-request-{turn + 1:03d}"
            target = _sample_target(rng, length, turn)
            if turn:
                messages.extend(
                    [
                        {
                            "role": "assistant",
                            "content": "I reviewed the current evidence and will preserve prior constraints.",
                        },
                        {
                            "role": "user",
                            "content": f"Continue with step {turn + 1}; incorporate the new evidence.",
                        },
                    ]
                )
            actual = tokenizer.count_request(messages, tools)
            section = 0
            while actual < target:
                section += 1
                messages[-1]["content"] += f"\n\nEvidence section {section}: {context}"
                actual = tokenizer.count_request(messages, tools)
            think_time = 0 if turn == 0 else _think_time_ms(rng, timing)
            if turn:
                arrival += think_time
            records.append(
                {
                    "request_id": request_id,
                    "dataset_id": dataset_id,
                    "chain_id": chain_id,
                    "parent_request_id": previous_id,
                    "arrival_offset_ms": arrival,
                    "think_time_ms": think_time,
                    "body": {
                        "messages": json.loads(json.dumps(messages)),
                        "tools": tools,
                    },
                    "expected_output": {"kind": "text", "allowed_finish_reasons": ["stop"]},
                    "workload_tags": {
                        "content_type": "natural_language+skill+tool_schema",
                        "chain_depth": str(turn + 1),
                    },
                }
            )
            token_records.append(
                {
                    "request_id": request_id,
                    "input_tokens": actual,
                    "target_tokens": target,
                    "incremental_tokens": actual - previous_tokens,
                    "tokenizer_fingerprint": tokenizer.fingerprint,
                }
            )
            previous_id = request_id
            previous_tokens = actual
    return records, token_records, {"timing": dict(timing), "length": dict(length)}

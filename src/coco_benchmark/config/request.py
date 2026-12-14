from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

from coco_benchmark.domain.budgets import OutputPlan
from coco_benchmark.domain.request import RequestProfile, SamplingIntent

_GENERATION_FIELDS = {
    "max_output_tokens",
    "temperature",
    "top_p",
    "seed",
    "presence_penalty",
    "frequency_penalty",
    "logprobs",
    "ignore_eos",
    "stop",
}


def load_request_profile(path: Path | None) -> RequestProfile:
    if path is None:
        return RequestProfile()
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, Mapping):
        raise TypeError("request config must be a mapping")
    unknown_sections = set(value) - {"schema_version", "generation", "tools", "response", "output"}
    if unknown_sections:
        raise ValueError(f"unknown request config sections: {sorted(unknown_sections)}")
    generation = value.get("generation", {})
    tools = value.get("tools", {})
    response = value.get("response", {})
    if not all(isinstance(item, Mapping) for item in (generation, tools, response)):
        raise TypeError("generation, tools, and response must be mappings")
    unknown_generation = set(generation) - _GENERATION_FIELDS
    if unknown_generation:
        raise ValueError(f"unknown generation fields: {sorted(unknown_generation)}")
    tool_mode = str(tools.get("mode", "preserve"))
    if tool_mode not in {"preserve", "none", "auto", "required"}:
        raise ValueError("tools.mode must be preserve, none, auto, or required")
    stop = generation.get("stop", [])
    if not isinstance(stop, list) or not all(isinstance(item, str) for item in stop):
        raise TypeError("generation.stop must be a list of strings")
    sampling = SamplingIntent(
        max_output_tokens=int(generation.get("max_output_tokens", 256)),
        temperature=_optional(generation, "temperature"),
        top_p=_optional(generation, "top_p"),
        seed=_optional(generation, "seed"),
        presence_penalty=_optional(generation, "presence_penalty"),
        frequency_penalty=_optional(generation, "frequency_penalty"),
        logprobs=_optional(generation, "logprobs"),
        ignore_eos=bool(generation.get("ignore_eos", False)),
    )
    stream = bool(response.get("stream", True))
    if not stream:
        raise ValueError("response.stream=false is not supported by the streaming benchmark")
    output = None
    if "output" in value:
        if "max_output_tokens" in generation:
            raise ValueError("output conflicts with generation.max_output_tokens")
        plan = value["output"]
        if not isinstance(plan, Mapping) or not isinstance(plan.get("caps"), list):
            raise ValueError("output requires a caps list")
        mode = plan.get("mode")
        allowed = {"mode", "caps"}
        if mode == "buckets":
            allowed.update({"weights", "seed"})
            if not isinstance(plan.get("weights"), list) or type(plan.get("seed", 42)) is not int:
                raise ValueError("output buckets require a weights list and integer seed")
        elif mode != "sequence":
            raise ValueError("output.mode must be buckets or sequence")
        if set(plan) - allowed:
            raise ValueError("unsupported output fields")
        output = OutputPlan(
            tuple(plan["caps"]),
            tuple(plan["weights"]) if mode == "buckets" else None,
            plan.get("seed", 42),
        )
    return RequestProfile(
        output=output,
        sampling=sampling,
        tool_choice=None if tool_mode == "preserve" else tool_mode,
        stream=stream,
        include_usage=bool(response.get("include_usage", True)),
        stop=tuple(stop),
    )


def _optional(value: Mapping[str, Any], key: str) -> Any:
    return value.get(key)

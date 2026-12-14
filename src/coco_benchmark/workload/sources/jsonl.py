from __future__ import annotations

import json
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

from coco_benchmark.domain.chat import tool_calls, tool_schema
from coco_benchmark.domain.request import (
    CanonicalRequest,
    ContentKind,
    ContentPart,
    Message,
    ResponseFormat,
    Role,
    SamplingIntent,
    ToolChoice,
    ToolDefinition,
)
from coco_benchmark.domain.workload import (
    ExpectedOutputShape,
    OutputKind,
    RequestSpec,
    TokenRange,
)

from .base import SourceMetadata


def _content_parts(value: Any) -> tuple[ContentPart, ...]:
    if isinstance(value, str):
        return (ContentPart(ContentKind.TEXT, value),)
    if not isinstance(value, list):
        raise TypeError("message content must be a string or a list")
    parts: list[ContentPart] = []
    for raw in value:
        if not isinstance(raw, Mapping):
            raise TypeError("content part must be an object")
        parts.append(
            ContentPart(
                kind=ContentKind(str(raw["kind"])),
                value=raw.get("value"),
                name=raw.get("name"),
                call_id=raw.get("call_id"),
            )
        )
    return tuple(parts)


def parse_request_spec(raw: Mapping[str, Any]) -> RequestSpec:
    body = raw.get("body", raw)
    if not isinstance(body, Mapping):
        raise TypeError("body must be an object")
    messages = tuple(
        Message(
            role=Role(str(message["role"])),
            content=_content_parts(
                (message.get("content") or "") if message.get("tool_calls") else message["content"]
            ),
            tool_calls=tuple(tool_calls(message.get("tool_calls", ()))),
            tool_call_id=message.get("tool_call_id"),
            name=message.get("name"),
        )
        for message in body["messages"]
    )
    sampling_raw = raw.get("sampling")
    sampling = None
    if isinstance(sampling_raw, Mapping):
        sampling = SamplingIntent(
            max_output_tokens=int(sampling_raw.get("max_output_tokens", 256)),
            temperature=sampling_raw.get("temperature"),
            top_p=sampling_raw.get("top_p"),
            seed=sampling_raw.get("seed"),
            presence_penalty=sampling_raw.get("presence_penalty"),
            frequency_penalty=sampling_raw.get("frequency_penalty"),
            logprobs=sampling_raw.get("logprobs"),
            ignore_eos=bool(sampling_raw.get("ignore_eos", False)),
        )
    tools = tuple(
        ToolDefinition(
            name=str(tool["name"]),
            description=str(tool.get("description", "")),
            parameters=tool.get("parameters", {}),
            strict=tool.get("strict"),
        )
        for tool in (tool_schema(t)["function"] for t in body.get("tools", ()))
    )
    expected_raw = raw.get("expected_output", {"kind": "text"})
    length_raw = expected_raw.get("length_bucket")
    length_bucket = (
        TokenRange(int(length_raw["minimum"]), int(length_raw["maximum"])) if length_raw else None
    )
    request = CanonicalRequest(
        # Legacy per-record model values remain readable, but a run-level
        # target always replaces them before protocol compilation.
        model_ref=str(body["model"]) if body.get("model") else None,
        messages=messages,
        sampling=sampling,
        tools=tools,
        tool_choice=body.get("tool_choice", ToolChoice.AUTO),
        response_format=ResponseFormat(body.get("response_format", "text")),
        response_schema=body.get("response_schema"),
        stop=tuple(body.get("stop", [])),
        stream=bool(body.get("stream", True)),
        session_hint=raw.get("session_hint"),
        metadata=raw.get("metadata", {}),
    )
    expected = ExpectedOutputShape(
        kind=OutputKind(expected_raw.get("kind", "text")),
        length_bucket=length_bucket,
        json_schema_ref=expected_raw.get("json_schema_ref"),
        allowed_tools=tuple(expected_raw.get("allowed_tools", [])),
        allowed_finish_reasons=tuple(expected_raw.get("allowed_finish_reasons", [])),
        quality_checks=tuple(expected_raw.get("quality_checks", [])),
    )
    return RequestSpec(
        request_id=str(raw["request_id"]),
        chain_id=str(raw["chain_id"]),
        parent_request_id=raw.get("parent_request_id"),
        arrival_offset_ms=int(raw.get("arrival_offset_ms", 0)),
        think_time_ms=raw.get("think_time_ms"),
        payload=request,
        expected_output=expected,
        workload_tags=raw.get("workload_tags", {}),
    )


class JsonlWorkloadSource:
    def __init__(self, path: Path) -> None:
        self._path = path

    def metadata(self) -> SourceMetadata:
        return SourceMetadata("jsonl_trace", str(self._path.resolve()))

    def iter_records(self) -> Iterator[Mapping[str, Any]]:
        with self._path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    value = json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(f"invalid JSON at line {line_number}: {error.msg}") from error
                if not isinstance(value, Mapping):
                    raise TypeError(f"line {line_number} must contain a JSON object")
                yield value

    def load(self) -> list[RequestSpec]:
        requests: list[RequestSpec] = []
        seen: set[str] = set()
        for line_number, raw in enumerate(self.iter_records(), start=1):
            try:
                request = parse_request_spec(raw)
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"invalid workload record {line_number}: {error}") from error
            if request.request_id in seen:
                raise ValueError(f"duplicate request_id: {request.request_id}")
            seen.add(request.request_id)
            requests.append(request)
        if not requests:
            raise ValueError("workload is empty")
        return requests

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from coco_benchmark.domain.request import CanonicalRequest
from coco_benchmark.domain.response import CanonicalResponse, ResponseEvent


@dataclass(frozen=True, slots=True)
class CapabilityDescriptor:
    protocol_name: str
    protocol_version: str
    streaming: bool
    tools: bool
    json_schema: bool
    usage_in_stream: bool
    logprobs: bool
    seed: bool
    request_id_propagation: bool
    token_event_granularity: str
    known_context_limit: int | None = None
    extensions: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class CompiledRequest:
    method: str
    path: str
    headers: Mapping[str, str]
    body: Mapping[str, Any]
    body_hash: str
    unmapped_fields: tuple[str, ...] = ()
    encoded_body: bytes = field(init=False, repr=False)

    def __post_init__(self) -> None:
        data = json.dumps(self.body, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        object.__setattr__(self, "encoded_body", data.encode("utf-8"))


@dataclass(frozen=True, slots=True)
class AttemptContext:
    run_id: str
    request_id: str
    attempt_id: str
    endpoint: str


class ProtocolAdapter(Protocol):
    async def discover(self, endpoint: str) -> CapabilityDescriptor: ...
    def compile(
        self, request: CanonicalRequest, capabilities: CapabilityDescriptor
    ) -> CompiledRequest: ...
    def execute(
        self, request: CompiledRequest, context: AttemptContext
    ) -> AsyncIterator[ResponseEvent]: ...
    def finalize(self, events: Sequence[ResponseEvent]) -> CanonicalResponse: ...

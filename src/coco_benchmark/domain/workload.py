from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum

from .common import Metadata
from .request import CanonicalRequest


class OutputKind(str, Enum):
    TEXT = "text"
    TOOL_CALL = "tool_call"
    MIXED = "mixed"
    JSON = "json"


@dataclass(frozen=True, slots=True)
class TokenRange:
    minimum: int
    maximum: int

    def __post_init__(self) -> None:
        if self.minimum < 0 or self.maximum < self.minimum:
            raise ValueError("invalid token range")


@dataclass(frozen=True, slots=True)
class ExpectedOutputShape:
    kind: OutputKind
    length_bucket: TokenRange | None = None
    json_schema_ref: str | None = None
    allowed_tools: tuple[str, ...] = ()
    allowed_finish_reasons: tuple[str, ...] = ()
    quality_checks: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class RequestSpec:
    request_id: str
    chain_id: str
    arrival_offset_ms: int
    payload: CanonicalRequest
    expected_output: ExpectedOutputShape
    parent_request_id: str | None = None
    think_time_ms: int | None = None
    workload_tags: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.arrival_offset_ms < 0:
            raise ValueError("arrival_offset_ms must be non-negative")
        if self.think_time_ms is not None and self.think_time_ms < 0:
            raise ValueError("think_time_ms must be non-negative")


@dataclass(frozen=True, slots=True)
class ConversationChain:
    chain_id: str
    requests: tuple[RequestSpec, ...]
    tenant_class: str | None = None
    priority_class: str | None = None
    metadata: Metadata = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.chain_id:
            raise ValueError("chain_id is required")
        seen: set[str] = set()
        last_offset = -1
        for request in self.requests:
            if request.chain_id != self.chain_id:
                raise ValueError("request chain_id does not match its container")
            if request.request_id in seen:
                raise ValueError(f"duplicate request_id: {request.request_id}")
            if request.parent_request_id and request.parent_request_id not in seen:
                raise ValueError("parent must appear before child in a linearized chain")
            if request.arrival_offset_ms < last_offset:
                raise ValueError("requests must be ordered by arrival_offset_ms")
            seen.add(request.request_id)
            last_offset = request.arrival_offset_ms

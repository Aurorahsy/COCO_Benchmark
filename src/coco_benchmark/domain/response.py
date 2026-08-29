from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from .common import Metadata


class ResponseEventType(str, Enum):
    ATTEMPT_STARTED = "attempt_started"
    CONNECTION_ESTABLISHED = "connection_established"
    HEADERS_RECEIVED = "headers_received"
    CHUNK_RECEIVED = "chunk_received"
    TOKEN_EMITTED = "token_emitted"
    TEXT_DELTA = "text_delta"
    REASONING_DELTA = "reasoning_delta"
    TOOL_CALL_DELTA = "tool_call_delta"
    USAGE_RECEIVED = "usage_received"
    FINISH_RECEIVED = "finish_received"
    STREAM_CLOSED = "stream_closed"
    ATTEMPT_ERROR = "attempt_error"
    ATTEMPT_CANCELLED = "attempt_cancelled"


@dataclass(frozen=True, slots=True)
class ResponseEvent:
    run_id: str
    request_id: str
    attempt_id: str
    sequence_no: int
    event_type: ResponseEventType
    client_monotonic_ns: int
    client_wall_time: str
    payload: Mapping[str, Any] = field(default_factory=dict)
    native_event_type: str | None = None

    def __post_init__(self) -> None:
        if self.sequence_no < 0:
            raise ValueError("sequence_no must be non-negative")
        if self.client_monotonic_ns < 0:
            raise ValueError("client_monotonic_ns must be non-negative")


class ErrorCategory(str, Enum):
    TRANSPORT = "transport"
    TIMEOUT = "timeout"
    RATE_LIMIT = "rate_limit"
    OVERLOAD = "overload"
    INVALID_REQUEST = "invalid_request"
    CONTEXT_OVERFLOW = "context_overflow"
    ENGINE_ERROR = "engine_error"
    MALFORMED_STREAM = "malformed_stream"
    SCHEMA_INVALID = "schema_invalid"
    CANCELLED = "cancelled"


@dataclass(frozen=True, slots=True)
class Usage:
    input_tokens: int | None = None
    output_tokens: int | None = None
    cached_input_tokens: int | None = None


@dataclass(frozen=True, slots=True)
class CanonicalResponse:
    text: str = ""
    reasoning: str = ""
    tool_calls: tuple[Mapping[str, Any], ...] = ()
    usage: Usage | None = None
    finish_reason: str | None = None
    error_category: ErrorCategory | None = None
    error_message: str | None = None
    protocol_metadata: Metadata = field(default_factory=dict)

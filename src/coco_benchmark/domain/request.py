from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from .budgets import OutputPlan
from .common import Metadata


class Role(str, Enum):
    SYSTEM = "system"
    DEVELOPER = "developer"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


class ContentKind(str, Enum):
    TEXT = "text"
    JSON = "json"
    TOOL_CALL = "tool_call"
    TOOL_RESULT = "tool_result"


@dataclass(frozen=True, slots=True)
class ContentPart:
    kind: ContentKind
    value: Any
    name: str | None = None
    call_id: str | None = None


@dataclass(frozen=True, slots=True)
class Message:
    role: Role
    content: tuple[ContentPart, ...]
    name: str | None = None
    tool_calls: tuple[Mapping[str, Any], ...] = ()
    tool_call_id: str | None = None


@dataclass(frozen=True, slots=True)
class ToolDefinition:
    name: str
    description: str
    parameters: Mapping[str, Any]
    strict: bool | None = None


class ToolChoice(str, Enum):
    AUTO = "auto"
    NONE = "none"
    REQUIRED = "required"


class ResponseFormat(str, Enum):
    TEXT = "text"
    JSON_OBJECT = "json_object"
    JSON_SCHEMA = "json_schema"


@dataclass(frozen=True, slots=True)
class SamplingIntent:
    max_output_tokens: int
    temperature: float | None = None
    top_p: float | None = None
    seed: int | None = None
    presence_penalty: float | None = None
    frequency_penalty: float | None = None
    logprobs: bool | None = None
    ignore_eos: bool = False

    def __post_init__(self) -> None:
        if self.max_output_tokens <= 0:
            raise ValueError("max_output_tokens must be positive")
        if self.temperature is not None and self.temperature < 0:
            raise ValueError("temperature must be non-negative")
        if self.top_p is not None and not 0 < self.top_p <= 1:
            raise ValueError("top_p must be in (0, 1]")


@dataclass(frozen=True, slots=True)
class CanonicalRequest:
    model_ref: str | None
    messages: tuple[Message, ...]
    sampling: SamplingIntent | None = None
    tools: tuple[ToolDefinition, ...] = ()
    tool_choice: ToolChoice | str = ToolChoice.AUTO
    response_format: ResponseFormat = ResponseFormat.TEXT
    response_schema: Mapping[str, Any] | None = None
    stop: tuple[str, ...] = ()
    stream: bool = True
    include_usage: bool = True
    session_hint: str | None = None
    metadata: Metadata = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.messages:
            raise ValueError("at least one message is required")
        if self.response_format is ResponseFormat.JSON_SCHEMA and self.response_schema is None:
            raise ValueError("response_schema is required for json_schema responses")


@dataclass(frozen=True, slots=True)
class RequestProfile:
    """Run-level generation settings applied to every dataset request."""

    sampling: SamplingIntent = field(default_factory=lambda: SamplingIntent(256))
    tool_choice: ToolChoice | str | None = None
    stream: bool = True
    include_usage: bool = True
    stop: tuple[str, ...] = ()
    output: OutputPlan | None = None

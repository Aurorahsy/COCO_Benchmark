from __future__ import annotations

import json
from collections.abc import AsyncIterator, Sequence
from typing import Any

import httpx

from coco_benchmark.domain.common import content_hash
from coco_benchmark.domain.request import CanonicalRequest, ContentKind, ResponseFormat
from coco_benchmark.domain.response import (
    CanonicalResponse,
    ErrorCategory,
    ResponseEvent,
    ResponseEventType,
    Usage,
)
from coco_benchmark.telemetry import EventRecorder, SystemClock

from .base import AttemptContext, CapabilityDescriptor, CompiledRequest

_MAX_ERROR_BODY_CHARS = 2000


def _http_error_message(response: httpx.Response, secret: str | None = None) -> str:
    body = response.text.strip().replace("\x00", "")
    if secret:
        body = body.replace(secret, "[redacted]")
    if len(body) > _MAX_ERROR_BODY_CHARS:
        body = body[:_MAX_ERROR_BODY_CHARS] + "..."
    return f"HTTP {response.status_code}: {body or response.reason_phrase}"


def _http_error_category(response: httpx.Response) -> ErrorCategory:
    if response.status_code == 429:
        return ErrorCategory.RATE_LIMIT
    if response.status_code >= 500:
        return ErrorCategory.OVERLOAD
    body = response.text.lower()
    context_markers = (
        "context length",
        "context window",
        "maximum context",
        "max_model_len",
        "too many tokens",
        "input length",
    )
    if any(marker in body for marker in context_markers):
        return ErrorCategory.CONTEXT_OVERFLOW
    return ErrorCategory.INVALID_REQUEST


def _message_content(message: Any) -> str | list[dict[str, Any]]:
    if len(message.content) == 1 and message.content[0].kind is ContentKind.TEXT:
        return str(message.content[0].value)
    output: list[dict[str, Any]] = []
    for part in message.content:
        if part.kind is ContentKind.TEXT:
            output.append({"type": "text", "text": str(part.value)})
        elif part.kind is ContentKind.JSON:
            output.append({"type": "text", "text": json.dumps(part.value, ensure_ascii=False)})
        elif part.kind is ContentKind.TOOL_RESULT:
            output.append({"type": "text", "text": str(part.value)})
        else:
            raise ValueError(f"content kind {part.kind.value} is not supported in messages")
    return output


class InvalidStream(ValueError):
    """A frame violates the streaming response contract."""


def _validate_chunk(chunk: Any) -> None:
    if not isinstance(chunk, dict):
        raise InvalidStream("SSE data must be an object")
    if chunk.get("error") is not None:
        raise InvalidStream(f"stream error: {str(chunk['error'])[:_MAX_ERROR_BODY_CHARS]}")
    usage = chunk.get("usage")
    if usage is not None:
        if not isinstance(usage, dict):
            raise InvalidStream("invalid usage")
        details = usage.get("prompt_tokens_details")
        if details is not None and not isinstance(details, dict):
            raise InvalidStream("invalid prompt token details")
        for count in (
            usage.get("prompt_tokens"),
            usage.get("completion_tokens"),
            (details or {}).get("cached_tokens"),
        ):
            if count is not None and (type(count) is not int or count < 0):
                raise InvalidStream("invalid token count")
    choices = chunk.get("choices", [])
    if not isinstance(choices, list):
        raise InvalidStream("invalid choices")
    for choice in choices:
        if not isinstance(choice, dict) or choice.get("index", 0) != 0:
            raise InvalidStream("expected one completion per request")
        delta = choice.get("delta")
        if delta is not None and not isinstance(delta, dict):
            raise InvalidStream("invalid delta")
        for key in ("content", "reasoning_content"):
            value = (delta or {}).get(key)
            if value is not None and not isinstance(value, str):
                raise InvalidStream(f"invalid {key} delta")
        reason = choice.get("finish_reason")
        if reason is not None and (not isinstance(reason, str) or not reason.strip()):
            raise InvalidStream("invalid finish_reason")


def _merge_calls(events: Sequence[ResponseEvent]) -> tuple[dict[str, Any], ...]:
    calls: dict[int, dict[str, Any]] = {}
    for event in events:
        if event.event_type is not ResponseEventType.TOOL_CALL_DELTA:
            continue
        fragments = event.payload["tool_calls"]
        if not isinstance(fragments, list):
            raise InvalidStream("invalid tool call array")
        for part in fragments:
            if not isinstance(part, dict) or type(part.get("index")) is not int:
                raise InvalidStream("invalid tool call index")
            call = calls.setdefault(
                part["index"],
                {
                    "type": "function",
                    "function": {
                        "name": "",
                        "arguments": "",
                    },
                },
            )
            if part.get("id"):
                call["id"] = part["id"]
            function = part.get("function", {})
            if not isinstance(function, dict):
                raise InvalidStream("invalid tool function")
            for key in ("name", "arguments"):
                value = function.get(key)
                if value is not None:
                    if not isinstance(value, str):
                        raise InvalidStream(f"invalid tool {key}")
                    call["function"][key] += value
    for call in calls.values():
        fn = call["function"]
        if not fn["name"].strip() or not isinstance(json.loads(fn["arguments"]), dict):
            raise InvalidStream("tool call requires a name and JSON object arguments")
    return tuple(calls[index] for index in sorted(calls))


class OpenAIChatAdapter:
    """OpenAI-compatible Chat Completions streaming adapter.

    SSE boundaries are observable chunks, not guaranteed tokenizer tokens.
    """

    def __init__(
        self,
        client: httpx.AsyncClient,
        api_key: str | None = None,
        *,
        exact_url: bool = False,
    ) -> None:
        self._client = client
        self._api_key = api_key
        self._exact_url = exact_url

    async def discover_models(self, endpoint: str) -> tuple[str, ...]:
        headers = {"accept": "application/json"}
        if self._api_key:
            headers["authorization"] = f"Bearer {self._api_key}"
        response = await self._client.get(endpoint.rstrip("/") + "/v1/models", headers=headers)
        response.raise_for_status()
        payload = response.json()
        data = payload.get("data") if isinstance(payload, dict) else None
        if not isinstance(data, list):
            raise TypeError("/v1/models response must contain a data list")
        models = tuple(
            str(item["id"])
            for item in data
            if isinstance(item, dict) and isinstance(item.get("id"), str)
        )
        if not models:
            raise ValueError("/v1/models returned no model IDs")
        return models

    async def discover(self, endpoint: str) -> CapabilityDescriptor:
        return CapabilityDescriptor(
            protocol_name="openai_chat",
            protocol_version="v1",
            streaming=True,
            tools=True,
            json_schema=True,
            usage_in_stream=True,
            logprobs=True,
            seed=True,
            request_id_propagation=True,
            token_event_granularity="chunk",
        )

    def compile(
        self,
        request: CanonicalRequest,
        capabilities: CapabilityDescriptor,
    ) -> CompiledRequest:
        if not capabilities.streaming:
            raise ValueError("target does not support streaming")
        if request.sampling is None:
            raise ValueError("run-level request profile was not applied")
        messages: list[dict[str, Any]] = []
        for message in request.messages:
            compiled: dict[str, Any] = {
                "role": message.role.value,
                "content": _message_content(message),
            }
            if message.name:
                compiled["name"] = message.name
            if message.tool_calls:
                compiled["tool_calls"] = list(message.tool_calls)
            if message.tool_call_id:
                compiled["tool_call_id"] = message.tool_call_id
            messages.append(compiled)
        body: dict[str, Any] = {
            "model": request.model_ref,
            "messages": messages,
            "stream": request.stream,
            "max_tokens": request.sampling.max_output_tokens,
        }
        if request.stream and request.include_usage:
            body["stream_options"] = {"include_usage": True}
        if request.sampling.ignore_eos:
            body["ignore_eos"] = True
        optional_sampling = {
            "temperature": request.sampling.temperature,
            "top_p": request.sampling.top_p,
            "seed": request.sampling.seed,
            "presence_penalty": request.sampling.presence_penalty,
            "frequency_penalty": request.sampling.frequency_penalty,
            "logprobs": request.sampling.logprobs,
        }
        body.update({key: value for key, value in optional_sampling.items() if value is not None})
        if request.stop:
            body["stop"] = list(request.stop)
        if request.tools:
            body["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": tool.parameters,
                        **({"strict": tool.strict} if tool.strict is not None else {}),
                    },
                }
                for tool in request.tools
            ]
            body["tool_choice"] = (
                request.tool_choice.value
                if hasattr(request.tool_choice, "value")
                else request.tool_choice
            )
        if request.response_format is ResponseFormat.JSON_OBJECT:
            body["response_format"] = {"type": "json_object"}
        elif request.response_format is ResponseFormat.JSON_SCHEMA:
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": request.response_schema,
            }
        headers = {"content-type": "application/json", "accept": "text/event-stream"}
        return CompiledRequest("POST", "/v1/chat/completions", headers, body, content_hash(body))

    async def execute(
        self,
        request: CompiledRequest,
        context: AttemptContext,
    ) -> AsyncIterator[ResponseEvent]:
        recorder = EventRecorder(context.run_id, SystemClock())
        yield recorder.record(
            context.request_id, context.attempt_id, ResponseEventType.ATTEMPT_STARTED
        )
        try:
            url = (
                context.endpoint if self._exact_url else context.endpoint.rstrip("/") + request.path
            )
            headers = dict(request.headers)
            if self._api_key:
                headers["authorization"] = f"Bearer {self._api_key}"
            async with self._client.stream(
                request.method,
                url,
                headers=headers,
                content=request.encoded_body,
            ) as response:
                if response.is_error:
                    await response.aread()
                response.raise_for_status()
                yield recorder.record(
                    context.request_id,
                    context.attempt_id,
                    ResponseEventType.HEADERS_RECEIVED,
                    {
                        "status_code": response.status_code,
                        "request_id": response.headers.get("x-request-id"),
                    },
                )
                async for line in response.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if not data:
                        continue
                    if data == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data)
                    except json.JSONDecodeError as error:
                        raise ValueError(f"malformed SSE JSON: {error.msg}") from error
                    _validate_chunk(chunk)
                    yield recorder.record(
                        context.request_id,
                        context.attempt_id,
                        ResponseEventType.CHUNK_RECEIVED,
                        {"id": chunk.get("id")},
                        "chat.completion.chunk",
                    )
                    usage = chunk.get("usage")
                    if usage:
                        yield recorder.record(
                            context.request_id,
                            context.attempt_id,
                            ResponseEventType.USAGE_RECEIVED,
                            usage,
                        )
                    for choice in chunk.get("choices", []):
                        delta = choice.get("delta") or {}
                        if delta.get("content"):
                            yield recorder.record(
                                context.request_id,
                                context.attempt_id,
                                ResponseEventType.TEXT_DELTA,
                                {"text": delta["content"]},
                            )
                        if delta.get("reasoning_content"):
                            yield recorder.record(
                                context.request_id,
                                context.attempt_id,
                                ResponseEventType.REASONING_DELTA,
                                {"text": delta["reasoning_content"]},
                            )
                        if delta.get("tool_calls"):
                            yield recorder.record(
                                context.request_id,
                                context.attempt_id,
                                ResponseEventType.TOOL_CALL_DELTA,
                                {"tool_calls": delta["tool_calls"]},
                            )
                        if choice.get("finish_reason") is not None:
                            yield recorder.record(
                                context.request_id,
                                context.attempt_id,
                                ResponseEventType.FINISH_RECEIVED,
                                {"finish_reason": choice["finish_reason"]},
                            )
            yield recorder.record(
                context.request_id, context.attempt_id, ResponseEventType.STREAM_CLOSED
            )
        except (httpx.HTTPError, ValueError) as error:
            category = ErrorCategory.TRANSPORT
            if isinstance(error, httpx.TimeoutException):
                category = ErrorCategory.TIMEOUT
            elif isinstance(error, httpx.HTTPStatusError):
                category = _http_error_category(error.response)
            elif isinstance(error, ValueError):
                category = ErrorCategory.MALFORMED_STREAM
            message = (
                _http_error_message(error.response, self._api_key)
                if isinstance(error, httpx.HTTPStatusError)
                else str(error)
            )
            if self._api_key:
                message = message.replace(self._api_key, "[redacted]")
            yield recorder.record(
                context.request_id,
                context.attempt_id,
                ResponseEventType.ATTEMPT_ERROR,
                {
                    "category": category.value,
                    "message": message,
                },
            )

    @staticmethod
    def finalize(events: Sequence[ResponseEvent]) -> CanonicalResponse:
        text = "".join(
            str(event.payload.get("text", ""))
            for event in events
            if event.event_type is ResponseEventType.TEXT_DELTA
        )
        reasoning = "".join(
            str(event.payload.get("text", ""))
            for event in events
            if event.event_type is ResponseEventType.REASONING_DELTA
        )
        finish_event = next(
            (
                event
                for event in reversed(events)
                if event.event_type is ResponseEventType.FINISH_RECEIVED
            ),
            None,
        )
        usage_event = next(
            (
                event
                for event in reversed(events)
                if event.event_type is ResponseEventType.USAGE_RECEIVED
            ),
            None,
        )
        error_event = next(
            (
                event
                for event in reversed(events)
                if event.event_type is ResponseEventType.ATTEMPT_ERROR
            ),
            None,
        )
        usage = None
        if usage_event:
            usage = Usage(
                input_tokens=usage_event.payload.get("prompt_tokens"),
                output_tokens=usage_event.payload.get("completion_tokens"),
                cached_input_tokens=(usage_event.payload.get("prompt_tokens_details") or {}).get(
                    "cached_tokens"
                ),
            )
        error_category = (
            ErrorCategory(str(error_event.payload["category"])) if error_event else None
        )
        message = str(error_event.payload.get("message")) if error_event else None
        calls = ()
        reason = finish_event.payload["finish_reason"] if finish_event else None
        if error_event is None:
            try:
                if not finish_event or events[-1].event_type is not ResponseEventType.STREAM_CLOSED:
                    raise ValueError("incomplete chat stream: missing finish or stream close")
                calls = _merge_calls(events)
                if reason == "tool_calls" and not calls:
                    raise ValueError("missing tool calls")
                if not (text.strip() or reasoning.strip() or calls):
                    raise ValueError("empty chat completion")
            except ValueError as error:
                error_category = ErrorCategory.MALFORMED_STREAM
                message = str(error)
        return CanonicalResponse(
            text=text,
            reasoning=reasoning,
            tool_calls=calls,
            usage=usage,
            finish_reason=reason,
            error_category=error_category,
            error_message=message,
        )

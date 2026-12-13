import json

import httpx
import pytest

from coco_benchmark.domain.request import (
    CanonicalRequest,
    ContentKind,
    ContentPart,
    Message,
    Role,
    SamplingIntent,
)
from coco_benchmark.domain.response import ResponseEventType
from coco_benchmark.protocols import OpenAIChatAdapter
from coco_benchmark.protocols.base import AttemptContext


@pytest.mark.asyncio
async def test_openai_chat_compiles_and_parses_sse() -> None:
    observed_body = None

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal observed_body
        observed_body = json.loads((await request.aread()).decode())
        content = (
            'data: {"id":"chunk-1","choices":[{"delta":{"content":"Hel"},"finish_reason":null}]}\n\n'
            'data: {"id":"chunk-2","choices":[{"delta":{"content":"lo"},"finish_reason":"stop"}]}\n\n'
            'data: {"id":"chunk-3","choices":[],"usage":{"prompt_tokens":4,"completion_tokens":2,"total_tokens":6}}\n\n'
            "data: [DONE]\n\n"
        )
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=content)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        adapter = OpenAIChatAdapter(client)
        capabilities = await adapter.discover("http://test")
        request = CanonicalRequest(
            "model",
            (Message(Role.USER, (ContentPart(ContentKind.TEXT, "hello"),)),),
            SamplingIntent(16, temperature=0.0, ignore_eos=True),
        )
        compiled = adapter.compile(request, capabilities)
        events = [
            event
            async for event in adapter.execute(
                compiled,
                AttemptContext("run", "request", "attempt", "http://test"),
            )
        ]
        response = adapter.finalize(events)

    assert observed_body["stream"] is True
    assert observed_body["ignore_eos"] is True
    assert observed_body["messages"][0]["content"] == "hello"
    assert response.text == "Hello"
    assert response.finish_reason == "stop"
    assert response.usage.output_tokens == 2
    assert events[0].event_type is ResponseEventType.ATTEMPT_STARTED
    assert events[-1].event_type is ResponseEventType.STREAM_CLOSED


@pytest.mark.asyncio
async def test_openai_chat_normalizes_http_error() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, text="rate limited")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        adapter = OpenAIChatAdapter(client)
        capabilities = await adapter.discover("http://test")
        request = CanonicalRequest(
            "model",
            (Message(Role.USER, (ContentPart(ContentKind.TEXT, "hello"),)),),
            SamplingIntent(8),
        )
        events = [
            event
            async for event in adapter.execute(
                adapter.compile(request, capabilities),
                AttemptContext("run", "request", "attempt", "http://test"),
            )
        ]
    response = adapter.finalize(events)
    assert response.error_category.value == "rate_limit"
    assert response.error_message == "HTTP 429: rate limited"
    assert events[-1].event_type is ResponseEventType.ATTEMPT_ERROR


@pytest.mark.asyncio
async def test_openai_chat_preserves_context_overflow_detail() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            400,
            json={"error": {"message": "maximum context length is 40960 tokens"}},
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        adapter = OpenAIChatAdapter(client)
        request = CanonicalRequest(
            "model",
            (Message(Role.USER, (ContentPart(ContentKind.TEXT, "hello"),)),),
            SamplingIntent(8),
        )
        events = [
            event
            async for event in adapter.execute(
                adapter.compile(request, await adapter.discover("http://test")),
                AttemptContext("run", "request", "attempt", "http://test"),
            )
        ]

    response = adapter.finalize(events)
    assert response.error_category.value == "context_overflow"
    assert "maximum context length is 40960 tokens" in response.error_message


@pytest.mark.asyncio
async def test_openai_chat_discovers_served_models() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/models"
        return httpx.Response(200, json={"data": [{"id": "model-a"}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        models = await OpenAIChatAdapter(client).discover_models("http://test")

    assert models == ("model-a",)


async def replay_chunks(chunks):
    stream = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
    transport = httpx.MockTransport(lambda req: httpx.Response(200, text=stream))
    async with httpx.AsyncClient(transport=transport) as client:
        adapter = OpenAIChatAdapter(client)
        request = CanonicalRequest(
            "m", (Message(Role.USER, (ContentPart(ContentKind.TEXT, "hi"),)),), SamplingIntent(10)
        )
        compiled = adapter.compile(request, await adapter.discover("http://test"))
        events = [
            e async for e in adapter.execute(compiled, AttemptContext("r", "q", "a", "http://test"))
        ]
        return adapter.finalize(events), events


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "chunk",
    [
        {"choices": [{"delta": {"role": "assistant"}, "finish_reason": "stop"}]},
        {"choices": [{"delta": {"content": "unfinished"}}]},
        {"usage": {"completion_tokens": 0}},
        {"error": {"message": "failed"}},
        {"usage": {"completion_tokens": "bad"}},
        {"choices": [None]},
    ],
)
async def test_rejects_invalid_completions(chunk):
    from coco_benchmark.metrics import derive_attempt_latency

    response, events = await replay_chunks([chunk])
    assert response.error_category.value == "malformed_stream"
    if "unfinished" not in str(chunk):
        assert derive_attempt_latency(events).ttft_ms is None


@pytest.mark.asyncio
async def test_tool_call_without_text_reassembled():
    parts = [
        {"index": 0, "id": "id", "function": {"name": "find", "arguments": "{"}},
        {"index": 0, "function": {"arguments": "}"}},
    ]
    response, _ = await replay_chunks(
        [{"choices": [{"delta": {"tool_calls": [part]}}]} for part in parts]
        + [{"choices": [{"finish_reason": "tool_calls"}]}]
    )
    assert response.error_category is None
    assert response.tool_calls[0]["function"] == {"name": "find", "arguments": "{}"}

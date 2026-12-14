import asyncio
import json
from dataclasses import replace

import httpx
import pytest

from coco_benchmark.protocols import OpenAIChatAdapter
from coco_benchmark.replay import MvpRunner, RuntimeTarget
from coco_benchmark.replay.assembly import assemble_request
from coco_benchmark.workload.sources.jsonl import parse_request_spec

pytestmark = pytest.mark.asyncio
TARGET = RuntimeTarget("http://test", "demo")


def spec(name, offset=0, parent=None):
    item = parse_request_spec(
        {
            "request_id": name,
            "chain_id": "c",
            "arrival_offset_ms": offset,
            "messages": [{"role": "user", "content": name}],
        }
    )
    return replace(item, parent_request_id=parent)


def ok():
    return httpx.Response(
        200, text='data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}\n\n'
    )


def name_of(request):
    return json.loads(request.content)["messages"][0]["content"]


def rows(path):
    return [json.loads(line) for line in (path / "requests.jsonl").read_text().splitlines()]


def stats(path):
    return json.loads((path / "receipt.json").read_text())["metadata"]["scheduler"]


async def test_sliding_window_and_wire_parity(tmp_path):
    entered = asyncio.Queue()
    gates = [asyncio.Event() for _ in range(103)]
    exited = []
    specs = [spec(f"请求{i}") for i in range(len(gates))]
    bodies = []

    async def handler(request):
        index = int(name_of(request)[2:])
        bodies.append(request.content)
        assert request.headers["authorization"] == "Bearer secret"
        entered.put_nowait(index)
        await gates[index].wait()
        exited.append(index)
        return ok()

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        adapter = OpenAIChatAdapter(client, "secret")
        capabilities = await adapter.discover(TARGET.endpoint)
        legacy = []
        for item in specs:
            compiled = adapter.compile(assemble_request(item.payload, TARGET), capabilities)
            assert "authorization" not in compiled.headers
            legacy.append(httpx.Request("POST", TARGET.endpoint, json=compiled.body).content)
        runner = MvpRunner(adapter, TARGET, tmp_path, max_in_flight=50, candidates=50)
        async with asyncio.timeout(5):
            task = asyncio.create_task(runner.run(specs))
            try:
                assert [await entered.get() for _ in range(50)] == list(range(50))
                assert entered.empty()
                for i in (4, 9, 16):
                    gates[i].set()
                assert [await entered.get() for _ in range(3)] == [50, 51, 52]
                assert sorted(exited) == [4, 9, 16] and entered.empty()
            finally:
                for gate in gates:
                    gate.set()
                result = await task
    assert result.successful_requests == len(specs)
    assert bodies == legacy
    assert {r["request_id"] for r in rows(tmp_path)} == {s.request_id for s in specs}
    assert stats(tmp_path)["peak_prepared_count"] == 100
    assert "secret" not in (tmp_path / "receipt.json").read_text()


@pytest.mark.parametrize("serial", [False, True])
async def test_parent_gate_is_opt_in_and_future_arrival_never_early(tmp_path, serial):
    entered = asyncio.Queue()
    release = asyncio.Event()

    async def handler(request):
        name = name_of(request)
        entered.put_nowait(name)
        if name == "parent":
            await release.wait()
        return ok()

    items = [spec("future", 30), spec("parent"), spec("child", parent="parent"), spec("other")]
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        runner = MvpRunner(
            OpenAIChatAdapter(client),
            TARGET,
            tmp_path,
            max_in_flight=2,
            candidates=0,
            wait_for_parent=serial,
        )
        async with asyncio.timeout(3):
            task = asyncio.create_task(runner.run(items))
            try:
                assert await entered.get() == "parent"
                assert await entered.get() == ("other" if serial else "child")
            finally:
                release.set()
                await task
    by_id = {row["request_id"]: row for row in rows(tmp_path)}
    for row in by_id.values():
        assert row["planned_ns"] <= row["eligible_ns"] <= row["slot_acquired_ns"]
        assert (
            row["slot_acquired_ns"]
            <= row["attempt_started_ns"]
            <= row["first_output_ns"]
            <= row["terminal_ns"]
        )
    assert (by_id["child"]["attempt_started_ns"] >= by_id["parent"]["terminal_ns"]) == serial


async def test_byte_limits_and_empty_inventory(tmp_path):
    async def handler(request):
        return ok()

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        adapter = OpenAIChatAdapter(client)
        size = len(
            adapter.compile(
                assemble_request(spec("a").payload, TARGET), await adapter.discover(TARGET.endpoint)
            ).encoded_body
        )
        runner = MvpRunner(
            adapter,
            TARGET,
            tmp_path,
            max_in_flight=2,
            max_prepared_bytes=size,
            max_in_flight_bytes=size,
        )
        await runner.run([spec("a"), spec("b"), spec("c")])
        data = stats(tmp_path)
        assert data["peak_prepared_bytes"] == data["peak_in_flight_bytes"] == size
        assert data["peak_prepared_count"] == 1
        tmp_path = tmp_path / "no-candidates"
        runner = MvpRunner(adapter, TARGET, tmp_path, max_in_flight=1, candidates=0)
        await runner.run([spec("a"), spec("b")])
        assert stats(tmp_path)["stockouts"] == 1
        assert stats(tmp_path)["stockout_wait_ms"] == rows(tmp_path)[1]["stockout_wait_ms"] > 0


async def test_preflight_before_monitor_or_send(tmp_path):
    calls = []
    async with httpx.AsyncClient(transport=httpx.MockTransport(calls.append)) as client:
        runner = MvpRunner(
            OpenAIChatAdapter(client),
            TARGET,
            tmp_path,
            max_in_flight=1,
            candidates=0,
            max_in_flight_bytes=512,
            wait_for_parent=True,
        )
        with pytest.raises(ValueError, match="exceeds byte limit"):
            await runner.run(
                [spec("a"), spec("大" * 500)], on_prepared=lambda: calls.append("monitor")
            )
        with pytest.raises(ValueError, match="cyclic"):
            await runner.run([spec("a", parent="b"), spec("b", parent="a")])
    assert not calls and not list(tmp_path.iterdir())


@pytest.mark.parametrize("cancel", [True, False])
async def test_abort_joins_in_flight_tasks(tmp_path, cancel):
    started = asyncio.Event()
    drained = asyncio.Event()

    async def handler(request):
        if name_of(request) == "a":
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                drained.set()
        raise RuntimeError("transport failed")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        runner = MvpRunner(OpenAIChatAdapter(client), TARGET, tmp_path, max_in_flight=2)
        async with asyncio.timeout(3):
            task = asyncio.create_task(runner.run([spec("a"), spec("b", 10000 if cancel else 0)]))
            await started.wait()
            if cancel:
                task.cancel()
            with pytest.raises(asyncio.CancelledError if cancel else RuntimeError):
                await task
    assert drained.is_set()
    assert not (tmp_path / "receipt.json").exists()


async def test_released_child_displaces_future_body(tmp_path):
    order = []

    async def handler(request):
        order.append(name_of(request))
        return ok()

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        adapter = OpenAIChatAdapter(client)
        size = len(
            adapter.compile(
                assemble_request(spec("a").payload, TARGET), await adapter.discover(TARGET.endpoint)
            ).encoded_body
        )
        runner = MvpRunner(
            adapter,
            TARGET,
            tmp_path,
            max_in_flight=1,
            candidates=1,
            max_prepared_bytes=size * 2,
            wait_for_parent=True,
        )
        await runner.run([spec("a"), spec("bb", parent="a"), spec("c", 100)])
    assert order == ["a", "bb", "c"]
    assert stats(tmp_path)["peak_prepared_bytes"] == 2 * size

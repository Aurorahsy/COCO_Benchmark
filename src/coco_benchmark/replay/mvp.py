from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic_ns
from typing import Any
from uuid import uuid4

from coco_benchmark.domain.common import to_primitive
from coco_benchmark.domain.response import ResponseEvent
from coco_benchmark.domain.workload import RequestSpec
from coco_benchmark.metrics import RequestMetricSummary, summarize_request
from coco_benchmark.protocols.base import AttemptContext, ProtocolAdapter

from .assembly import RuntimeTarget, assemble_request


@dataclass(frozen=True, slots=True)
class MvpRunResult:
    run_id: str
    total_requests: int
    successful_requests: int
    failed_requests: int
    started_at: str
    finished_at: str
    output_directory: str


class MvpRunner:
    def __init__(
        self,
        adapter: ProtocolAdapter,
        target: RuntimeTarget,
        output_directory: Path,
        max_in_flight: int = 128,
    ) -> None:
        if max_in_flight <= 0:
            raise ValueError("max_in_flight must be positive")
        self._adapter = adapter
        self._target = target
        self._output_directory = output_directory
        self._max_in_flight = max_in_flight

    async def run(
        self,
        requests: list[RequestSpec],
        run_id: str | None = None,
    ) -> MvpRunResult:
        if not requests:
            raise ValueError("at least one request is required")
        actual_run_id = run_id or str(uuid4())
        started_at = datetime.now(UTC).isoformat()
        self._output_directory.mkdir(parents=True, exist_ok=True)
        events_path = self._output_directory / "events.jsonl"
        requests_path = self._output_directory / "requests.jsonl"
        capabilities = await self._adapter.discover(self._target.endpoint)
        semaphore = asyncio.Semaphore(self._max_in_flight)
        start_ns = monotonic_ns()
        event_handle = events_path.open("w", encoding="utf-8")
        request_handle = requests_path.open("w", encoding="utf-8")

        async def execute_one(spec: RequestSpec) -> RequestMetricSummary:
            target_ns = start_ns + spec.arrival_offset_ms * 1_000_000
            delay_seconds = max(0, target_ns - monotonic_ns()) / 1_000_000_000
            if delay_seconds:
                await asyncio.sleep(delay_seconds)
            async with semaphore:
                attempt_id = f"{spec.request_id}:1"
                request = assemble_request(spec.payload, self._target)
                compiled = self._adapter.compile(request, capabilities)
                context = AttemptContext(
                    actual_run_id,
                    spec.request_id,
                    attempt_id,
                    self._target.endpoint,
                )
                events: list[ResponseEvent] = []
                async for event in self._adapter.execute(compiled, context):
                    events.append(event)
                    event_handle.write(json.dumps(to_primitive(event), ensure_ascii=False) + "\n")
                    event_handle.flush()
                response = self._adapter.finalize(events)
                summary = summarize_request(spec.request_id, attempt_id, events, response)
                record: dict[str, Any] = {
                    **to_primitive(summary),
                    "chain_id": spec.chain_id,
                    "arrival_offset_ms": spec.arrival_offset_ms,
                    "workload_tags": dict(spec.workload_tags),
                }
                request_handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                request_handle.flush()
                return summary

        try:
            summaries = await asyncio.gather(*(execute_one(spec) for spec in requests))
        finally:
            event_handle.close()
            request_handle.close()
        finished_at = datetime.now(UTC).isoformat()
        successful = sum(summary.success for summary in summaries)
        result = MvpRunResult(
            run_id=actual_run_id,
            total_requests=len(summaries),
            successful_requests=successful,
            failed_requests=len(summaries) - successful,
            started_at=started_at,
            finished_at=finished_at,
            output_directory=str(self._output_directory.resolve()),
        )
        run_record = {
            **to_primitive(result),
            "target": {
                "endpoint": self._target.endpoint,
                "model": self._target.model,
            },
            "protocol_capabilities": to_primitive(capabilities),
            "output_files": {
                "events": events_path.name,
                "requests": requests_path.name,
            },
        }
        (self._output_directory / "run.json").write_text(
            json.dumps(run_record, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return result

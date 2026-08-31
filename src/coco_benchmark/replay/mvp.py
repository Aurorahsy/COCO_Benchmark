from __future__ import annotations

import asyncio
import json
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic_ns
from typing import Any
from uuid import uuid4

from coco_benchmark.domain.common import content_hash, to_primitive
from coco_benchmark.domain.response import ResponseEvent
from coco_benchmark.domain.run import (
    ArtifactReference,
    BenchmarkRunReceipt,
    ExperimentInputContract,
    RunStatus,
    RunTimeWindow,
)
from coco_benchmark.domain.workload import RequestSpec
from coco_benchmark.metrics import (
    RequestMetricSummary,
    SlaThresholds,
    aggregate_sla,
    summarize_request,
)
from coco_benchmark.protocols.base import AttemptContext, ProtocolAdapter

from .assembly import RuntimeTarget, assemble_request
from .state import RunLifecycle
from .validation import client_self_check, validate_stability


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
        progress_callback: Callable[[int, int, int, int], None] | None = None,
        run_metadata: Mapping[str, Any] | None = None,
    ) -> None:
        if max_in_flight <= 0:
            raise ValueError("max_in_flight must be positive")
        self._adapter = adapter
        self._target = target
        self._output_directory = output_directory
        self._max_in_flight = max_in_flight
        self._progress_callback = progress_callback
        self._run_metadata = dict(run_metadata or {})

    async def run(
        self,
        requests: list[RequestSpec],
        run_id: str | None = None,
    ) -> MvpRunResult:
        if not requests:
            raise ValueError("at least one request is required")
        actual_run_id = run_id or str(uuid4())
        lifecycle = RunLifecycle()
        lifecycle.transition(RunStatus.RUNNING)
        started_at = datetime.now(UTC).isoformat()
        self._output_directory.mkdir(parents=True, exist_ok=True)
        events_path = self._output_directory / "events.jsonl"
        requests_path = self._output_directory / "requests.jsonl"
        capabilities = await self._adapter.discover(self._target.endpoint)
        semaphore = asyncio.Semaphore(self._max_in_flight)
        start_ns = monotonic_ns()
        dispatch_lags: list[float] = []
        event_handle = events_path.open("w", encoding="utf-8")
        request_handle = requests_path.open("w", encoding="utf-8")
        completed = 0
        succeeded = 0

        async def execute_one(spec: RequestSpec) -> RequestMetricSummary:
            nonlocal completed, succeeded
            target_ns = start_ns + spec.arrival_offset_ms * 1_000_000
            delay_seconds = max(0, target_ns - monotonic_ns()) / 1_000_000_000
            if delay_seconds:
                await asyncio.sleep(delay_seconds)
            dispatch_lags.append(max(0, monotonic_ns() - target_ns) / 1_000_000)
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
                completed += 1
                succeeded += int(summary.success)
                if self._progress_callback:
                    self._progress_callback(
                        completed,
                        len(requests),
                        succeeded,
                        completed - succeeded,
                    )
                return summary

        try:
            summaries = await asyncio.gather(*(execute_one(spec) for spec in requests))
        finally:
            event_handle.close()
            request_handle.close()
        finished_at = datetime.now(UTC).isoformat()
        duration_ms = (monotonic_ns() - start_ns) / 1_000_000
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
                "receipt": "receipt.json",
            },
        }
        (self._output_directory / "run.json").write_text(
            json.dumps(run_record, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        stability = validate_stability(summaries)
        self_check = client_self_check(dispatch_lags)
        error_counts = Counter(
            item.error_category or "unknown" for item in summaries if not item.success
        )
        error_samples = list(
            dict.fromkeys(
                item.error_message for item in summaries if item.error_message is not None
            )
        )[:3]
        status = RunStatus.COMPLETED
        if result.failed_requests or not stability["stable"] or not self_check["healthy"]:
            status = RunStatus.DEGRADED
        lifecycle.transition(status)
        artifacts = tuple(
            ArtifactReference(
                kind=kind,
                path=path.name,
                content_hash=content_hash(path.read_text(encoding="utf-8")),
                records=records,
            )
            for kind, path, records in (
                ("events", events_path, len(events_path.read_text(encoding="utf-8").splitlines())),
                ("requests", requests_path, len(summaries)),
                ("run", self._output_directory / "run.json", 1),
            )
        )
        receipt = BenchmarkRunReceipt(
            schema_version="1.0",
            run_id=actual_run_id,
            status=status,
            input_contract=ExperimentInputContract(
                schema_version="1.0",
                workload_hash=content_hash(requests),
                request_count=len(requests),
                chain_count=len({item.chain_id for item in requests}),
                endpoint=self._target.endpoint,
                model=self._target.model,
                replay={"mode": "open_loop_trace", "max_in_flight": self._max_in_flight},
                evaluation=to_primitive(SlaThresholds()),
            ),
            time_window=RunTimeWindow(started_at, finished_at, duration_ms),
            request_counts={
                "total": len(summaries),
                "successful": successful,
                "failed": len(summaries) - successful,
            },
            error_counts=dict(error_counts),
            sla=aggregate_sla(summaries, SlaThresholds()),
            stability=stability,
            client_self_check=self_check,
            artifacts=artifacts,
            metadata={
                "status_history": lifecycle.history,
                "error_samples": error_samples,
                **self._run_metadata,
            },
        )
        (self._output_directory / "receipt.json").write_text(
            json.dumps(to_primitive(receipt), ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return result

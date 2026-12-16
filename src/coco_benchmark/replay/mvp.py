from __future__ import annotations

import asyncio
import json
from collections import Counter
from collections.abc import Callable, Mapping
from contextlib import ExitStack, closing
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from time import perf_counter_ns
from typing import Any
from uuid import uuid4

from coco_benchmark.domain.budgets import budget_status
from coco_benchmark.domain.common import content_hash, to_primitive
from coco_benchmark.domain.response import ResponseEvent, ResponseEventType
from coco_benchmark.domain.run import (
    ArtifactReference,
    BenchmarkRunReceipt,
    ExperimentInputContract,
    MeasurementWindow,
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
from coco_benchmark.metrics.live import LiveMetrics
from coco_benchmark.metrics.steady import SteadyPlan, evaluate_waves
from coco_benchmark.metrics.throughput import aggregate_throughput
from coco_benchmark.metrics.window import Observation, measure
from coco_benchmark.protocols.base import AttemptContext, CompiledRequest, ProtocolAdapter
from coco_benchmark.telemetry.pipeline import BatchPipeline, CaptureConfig, JsonlArtifact

from .arrivals import ArrivalPlan
from .assembly import ReplayLimits, RuntimeTarget, assemble_request
from .scheduler import Dispatch, ReplayScheduler
from .state import RunLifecycle
from .validation import client_self_check, validate_stability
from .waves import WaveScheduler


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
        thresholds: SlaThresholds | None = None,
        *,
        candidates: int | None = None,
        max_prepared_bytes: int = 256 * 1024**2,
        max_in_flight_bytes: int = 256 * 1024**2,
        wait_for_parent: bool = False,
        capture: CaptureConfig | None = None,
        window: MeasurementWindow | None = None,
        steady: SteadyPlan | None = None,
        lane_factory=None,
        live: LiveMetrics | None = None,
        sessions=None,
    ) -> None:
        self._limits = ReplayLimits(
            max_in_flight,
            max_in_flight if candidates is None else candidates,
            max_prepared_bytes,
            max_in_flight_bytes,
        )
        self._sessions = sessions
        self._live = live
        self._steady = steady
        self._lane_factory = lane_factory
        if steady and (
            not lane_factory or steady.concurrency != max_in_flight or window or wait_for_parent
        ):
            raise ValueError("steady requires matching lanes without trace windows or parents")
        self._window = window
        self._capture = capture or CaptureConfig()
        self._wait_for_parent = wait_for_parent
        self._adapter = adapter
        self._target = target
        self._output_directory = output_directory
        self._progress_callback = progress_callback
        self._run_metadata = dict(run_metadata or {})
        self._thresholds = thresholds or SlaThresholds()

    async def run(
        self,
        requests: list[RequestSpec],
        run_id: str | None = None,
        on_prepared: Callable[[], None] | None = None,
    ) -> MvpRunResult:
        if not requests:
            raise ValueError("at least one request is required")
        actual_run_id = run_id or str(uuid4())
        lifecycle = RunLifecycle()
        lifecycle.transition(RunStatus.RUNNING)
        self._output_directory.mkdir(parents=True, exist_ok=True)
        events_path = self._output_directory / "events.jsonl"
        requests_path = self._output_directory / "requests.jsonl"
        requests = list(requests)
        sessions = self._sessions
        blocked = sessions.blocked if sessions else {}
        profile = self._target.request_profile
        caps = (
            profile.output.resolve(len(requests))
            if profile.output
            else [profile.sampling.max_output_tokens] * len(requests)
        )
        capabilities = await self._adapter.discover(self._target.endpoint)

        def compile_one(index: int) -> CompiledRequest:
            request = assemble_request(requests[index].payload, self._target, cap=caps[index])
            return self._adapter.compile(request, capabilities)

        scheduler = ReplayScheduler(
            ArrivalPlan(requests, self._wait_for_parent), self._limits, compile_one
        )
        stopping = self._live.stopping if self._steady and self._live else lambda: False
        if self._steady:
            if self._steady.total != len(requests):
                raise ValueError("request count does not match steady plan")
            scheduler = WaveScheduler(
                self._steady, self._limits, compile_one, self._lane_factory, stopping, self._live
            )
        scheduler.preflight()
        if self._steady and self._live:
            search = self._run_metadata.get("adaptive_search", {})
            minimum = search.get("min_concurrency", 1)
            ceiling = min(scheduler.ceiling, search.get("max_concurrency", self._steady.total))
            if getattr(scheduler, "fixed_width", False):
                minimum = self._steady.concurrency
            self._live.activate(self._thresholds, ceiling, minimum)
        owner = asyncio.get_running_loop()
        spans: list[tuple[int, int]] = []
        dispatch_lags: list[float] = []
        terminal_types = {
            ResponseEventType.STREAM_CLOSED,
            ResponseEventType.ATTEMPT_ERROR,
            ResponseEventType.ATTEMPT_CANCELLED,
        }
        pending: dict[str, list[ResponseEvent]] = {}
        cancelled = 0
        completed = 0
        succeeded = 0

        budget_counts: Counter[str] = Counter()
        summaries: list[RequestMetricSummary] = []
        observations: list[Observation] = []

        async def execute_one(
            index: int, compiled: CompiledRequest, dispatch: Dispatch, adapter=None
        ) -> int:
            spec = requests[index]
            if sessions and index in self._steady.parents:
                try:
                    updated = await sessions.continuation(index, spec, requests)
                except asyncio.CancelledError:
                    if stopping():
                        return perf_counter_ns()
                    raise
                if not updated or stopping():
                    return perf_counter_ns()
                requests[index] = spec = updated
                if not self._steady.paced:
                    # A follow-up becomes eligible after its parent and think time.
                    ready = perf_counter_ns()
                    dispatch = replace(dispatch, eligible_ns=ready, acquired_ns=ready)
                compiled = compile_one(index)
                if len(compiled.encoded_body) > min(
                    self._limits.prepared_bytes, self._limits.in_flight_bytes
                ) // (self._live.max_target if self._live else self._steady.concurrency):
                    blocked[spec.request_id] = "request_size"
                    return perf_counter_ns()
            session_events = []
            attempt_id = f"{spec.request_id}:1"
            context = AttemptContext(
                actual_run_id,
                spec.request_id,
                attempt_id,
                self._target.endpoint,
            )
            terminal = None
            sequence = 0

            async def emit(event):
                put = pipeline.put((event, index, dispatch))
                if adapter is None:
                    await put
                else:
                    queued = asyncio.wrap_future(asyncio.run_coroutine_threadsafe(put, owner))
                    try:
                        await asyncio.shield(queued)
                    except asyncio.CancelledError:
                        # Preserve a racing terminal or delta before closing the attempt.
                        if stopping():
                            await queued
                            if event.event_type is ResponseEventType.ATTEMPT_CANCELLED:
                                return
                        raise

            try:
                async for event in (adapter or self._adapter).execute(compiled, context):
                    if (event.run_id, event.request_id, event.attempt_id) != (
                        actual_run_id,
                        spec.request_id,
                        attempt_id,
                    ):
                        raise ValueError(f"event identity mismatch for {attempt_id}")
                    if event.sequence_no != sequence or terminal is not None:
                        raise ValueError(
                            f"event sequence gap or duplicate for {attempt_id} at {sequence}"
                        )
                    if (sequence == 0) != (event.event_type is ResponseEventType.ATTEMPT_STARTED):
                        raise ValueError(f"invalid attempt start for {attempt_id}")
                    if sessions and index in sessions.needed:
                        session_events.append(event)
                    sequence += 1
                    if event.event_type in terminal_types:
                        terminal = event.client_monotonic_ns
                    await emit(event)
                    if event.event_type is ResponseEventType.ATTEMPT_STARTED and stopping():
                        raise asyncio.CancelledError
            except asyncio.CancelledError:
                if not stopping():
                    raise
                if terminal is None:
                    terminal = perf_counter_ns()
                    if sequence:
                        await emit(
                            ResponseEvent(
                                actual_run_id,
                                spec.request_id,
                                attempt_id,
                                sequence,
                                ResponseEventType.ATTEMPT_CANCELLED,
                                terminal,
                                datetime.now(UTC).isoformat(),
                            )
                        )
            if terminal is None:
                raise ValueError(f"missing terminal event for {attempt_id}")
            if session_events and not stopping():
                sessions.finish(index, spec, self._adapter.finalize(session_events), terminal)
            return terminal

        def summarize(index: int, dispatch: Dispatch, events: list[ResponseEvent]) -> dict:
            spec = requests[index]
            ready_ns, acquired_ns = dispatch.eligible_ns, dispatch.acquired_ns
            offset = (ready_ns - start_ns) // 1_000_000 if self._steady else spec.arrival_offset_ms
            target_ns = start_ns + offset * 1_000_000
            attempt_id = events[0].attempt_id
            sent_ns = events[0].client_monotonic_ns
            spans.append((sent_ns, events[-1].client_monotonic_ns))
            lag_ms = max(0, sent_ns - target_ns) / 1_000_000
            dispatch_lags.append(lag_ms)
            response = self._adapter.finalize(events)
            summary = summarize_request(spec.request_id, attempt_id, events, response)
            if self._live:
                self._live.observe(events[-1], index, summary)
            record: dict[str, Any] = {
                **to_primitive(summary),
                "chain_id": spec.chain_id,
                "tool_call_count": len(response.tool_calls),
                "arrival_offset_ms": offset,
                "plan_index": index,
                "max_output_tokens": caps[index],
                "output_budget_status": budget_status(
                    summary.output_tokens, caps[index], profile.sampling.ignore_eos
                ),
                "planned_ns": target_ns,
                "eligible_ns": ready_ns,
                "slot_acquired_ns": acquired_ns,
                "attempt_started_ns": sent_ns,
                "terminal_ns": events[-1].client_monotonic_ns,
                "dependency_wait_ms": (ready_ns - target_ns) / 1e6,
                "prepared_depth_after_dispatch": dispatch.depth,
                "stockout_wait_ms": dispatch.stockout_ns / 1e6,
                "queue_wait_ms": (acquired_ns - ready_ns - dispatch.stockout_ns) / 1e6,
                "first_output_ns": None
                if summary.ttft_ms is None
                else sent_ns + round(summary.ttft_ms * 1e6),
                "dispatch_lag_ms": lag_ms,
                "workload_tags": dict(spec.workload_tags),
            }
            if self._window or self._steady:
                observations.append(
                    Observation(summary, target_ns, sent_ns, events[-1].client_monotonic_ns)
                )
            budget_counts[record["output_budget_status"]] += 1
            summaries.append(summary)
            return record

        def consume(batch: list[tuple[ResponseEvent, int, Dispatch]]) -> list[bool]:
            nonlocal cancelled
            event_rows, request_rows = [], []
            for event, index, dispatch in batch:
                if self._live and event.event_type not in terminal_types:
                    self._live.observe(event, index)
                # A stream can finish between the stop signal and the lane interrupt.
                # Use the recorded terminal time, independent of writer backlog.
                if (
                    event.event_type in terminal_types
                    and stopping()
                    and event.client_monotonic_ns > self._live.stop_ns
                ):
                    event = replace(
                        event,
                        event_type=ResponseEventType.ATTEMPT_CANCELLED,
                        payload={},
                        native_event_type=None,
                    )
                pending.setdefault(event.attempt_id, []).append(event)
                if self._capture.sample == "minimal" and event.event_type in (
                    ResponseEventType.TEXT_DELTA,
                    ResponseEventType.REASONING_DELTA,
                    ResponseEventType.TOOL_CALL_DELTA,
                    ResponseEventType.CHUNK_RECEIVED,
                ):
                    event = replace(event, payload={})
                event_rows.append(to_primitive(event))
                if event.event_type is ResponseEventType.ATTEMPT_CANCELLED and stopping():
                    pending.pop(event.attempt_id)
                    cancelled += 1
                elif event.event_type in terminal_types:
                    request_rows.append(summarize(index, dispatch, pending.pop(event.attempt_id)))
            event_file.write(event_rows)
            request_file.write(request_rows)
            return [row["success"] for row in request_rows]

        def progress(success: bool) -> None:
            nonlocal completed, succeeded
            completed += 1
            succeeded += int(success)
            if self._progress_callback:
                self._progress_callback(completed, len(requests), succeeded, completed - succeeded)

        pipeline = BatchPipeline(self._capture, consume, progress)
        with ExitStack() as files:
            receipt_path = self._output_directory / "receipt.json"
            if receipt_path.exists():
                raise ValueError("output already contains a receipt, select a new run ID")
            event_file = JsonlArtifact(events_path)
            files.enter_context(closing(event_file.handle))
            request_file = JsonlArtifact(requests_path)
            files.enter_context(closing(request_file.handle))
            if on_prepared:
                on_prepared()
            started_at = datetime.now(UTC).isoformat()
            start_ns = perf_counter_ns()
            try:
                scheduler_stats = await pipeline.run(scheduler.run(start_ns, execute_one))
            finally:
                changes = self._live.freeze() if self._steady and self._live else []
        if changes:
            self._thresholds = SlaThresholds(**changes[-1]["sla"])
        runtime = {"adjustments": changes} if changes else {}
        if self._steady and self._steady.schedule == "waves" and changes:
            runtime["batch_ends"] = scheduler_stats.get("batch_ends", [])
        early_stop = None
        if stopping() and completed < len(requests):
            started = completed + cancelled
            early_stop = {
                "planned": len(requests),
                "started": started,
                "completed": completed,
                "cancelled": cancelled,
                "not_started": len(requests) - started,
                "end_ns": max(start_ns, self._live.stop_ns),
            }
            self._live.finish_partial(early_stop, start_ns, summaries)
        if (
            pending
            or (not early_stop and completed + len(blocked) != len(requests))
            or pipeline.accepted != event_file.records
        ):
            raise ValueError("incomplete telemetry, refusing to publish receipt")
        measurement = None
        if self._window:
            # Observe the full requested interval even when all sends finish early.
            _, end_ns, _ = self._window.bounds(start_ns)
            remaining = end_ns - perf_counter_ns()
            if remaining > 0:
                await asyncio.sleep(remaining / 1e9)
            measurement = measure(observations, start_ns, self._window, self._thresholds)
        finished_at = datetime.now(UTC).isoformat()
        duration_ns = (
            early_stop["end_ns"] if early_stop else max(end for _, end in spans)
        ) - start_ns
        duration_ms = duration_ns / 1_000_000
        sla = aggregate_sla(summaries, self._thresholds)
        if self._steady:
            sla["steady"] = evaluate_waves(
                observations,
                self._steady,
                self._thresholds,
                partial=bool(early_stop),
                blocked=blocked,
                **runtime,
            )
            sla["window_checks"]["steady"] = sla["steady"]["decision"]
        throughput = aggregate_throughput(
            summaries, spans, duration_ns, int(sla["goodput_requests"])
        )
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
            **runtime,
            **({"early_stop": early_stop} if early_stop else {}),
            "target": {
                "endpoint": self._target.endpoint,
                "model": self._target.model,
            },
            "trace_start_ns": start_ns,
            "measurement_window": to_primitive(self._window),
            "thresholds": to_primitive(self._thresholds),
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
        window_ok = all(check == "pass" for check in sla["window_checks"].values())
        if (
            result.failed_requests
            or not stability["stable"]
            or not self_check["healthy"]
            or not window_ok
        ):
            status = RunStatus.DEGRADED
        lifecycle.transition(status)
        run_path = self._output_directory / "run.json"
        artifacts = (
            event_file.reference(),
            request_file.reference(),
            ArtifactReference(
                "run", run_path.name, content_hash(run_path.read_text(encoding="utf-8")), 1
            ),
        )
        receipt = BenchmarkRunReceipt(
            schema_version="1.1",
            measurement=measurement,
            run_id=actual_run_id,
            status=status,
            input_contract=ExperimentInputContract(
                schema_version="1.0",
                workload_hash=content_hash(requests),
                request_count=len(requests),
                chain_count=len({item.chain_id for item in requests}),
                endpoint=self._target.endpoint,
                model=self._target.model,
                replay={
                    "mode": f"threaded_{self._steady.schedule}"
                    if self._steady
                    else "open_loop_trace",
                    **({"steady": self._steady.settings()} if self._steady else {}),
                    **to_primitive(self._limits),
                    **runtime,
                    "wait_for_parent": self._wait_for_parent,
                    "capture": to_primitive(self._capture),
                    "output_budget": {
                        "caps_hash": content_hash(caps),
                        "ignore_eos": profile.sampling.ignore_eos,
                        "counts": dict(Counter(str(x) for x in caps)),
                    },
                    "measurement_window": to_primitive(self._window),
                },
                evaluation=to_primitive(self._thresholds),
            ),
            time_window=RunTimeWindow(started_at, finished_at, duration_ms),
            request_counts={
                "total": len(summaries),
                "successful": successful,
                "failed": len(summaries) - successful,
            },
            error_counts=dict(error_counts),
            sla=sla,
            throughput=throughput,
            stability=stability,
            client_self_check=self_check,
            artifacts=artifacts,
            warnings=("event_queue_backpressure",) if pipeline.blocks else (),
            metadata={
                **self._run_metadata,
                **({"blocked": blocked} if blocked else {}),
                **({"early_stop": early_stop} if early_stop else {}),
                "status_history": lifecycle.history,
                "trace_start_ns": start_ns,
                "error_samples": error_samples,
                "output_budget_status": dict(budget_counts),
                "scheduler": scheduler_stats,
                "telemetry": pipeline.stats(),
            },
        )
        encoded = json.dumps(to_primitive(receipt), ensure_ascii=False, indent=2).encode("utf-8")
        receipt_path.with_suffix(".sha256").write_text(
            sha256(encoded).hexdigest() + "\n", encoding="ascii"
        )
        receipt_path.write_bytes(encoded)
        return result

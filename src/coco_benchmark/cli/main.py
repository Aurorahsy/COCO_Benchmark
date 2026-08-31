from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path
from time import monotonic
from uuid import uuid4

import httpx

from coco_benchmark import __version__
from coco_benchmark.domain.common import to_primitive
from coco_benchmark.engines import EngineMetricsMonitor, PrometheusEngineAdapter
from coco_benchmark.protocols import OpenAIChatAdapter
from coco_benchmark.replay import MvpRunner, RuntimeTarget
from coco_benchmark.workload.sources import JsonlWorkloadSource
from coco_benchmark.workload.synthetic import build_dataset, load_build_config

from .table import render_run_summary


class _ProgressPrinter:
    def __init__(self, minimum_interval: float = 0.2) -> None:
        self._minimum_interval = minimum_interval
        self._last_printed = 0.0

    def __call__(self, completed: int, total: int, successful: int, failed: int) -> None:
        now = monotonic()
        if completed != total and now - self._last_printed < self._minimum_interval:
            return
        percent = completed / total * 100
        print(
            f"\rProgress {completed}/{total} ({percent:6.2f}%) "
            f"successful={successful} failed={failed}",
            end="\n" if completed == total else "",
            file=sys.stderr,
            flush=True,
        )
        self._last_printed = now


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="coco-benchmark",
        description="Workload-faithful LLM serving benchmark",
    )
    parser.add_argument("--version", action="version", version=__version__)
    subparsers = parser.add_subparsers(dest="command")
    validate = subparsers.add_parser("validate-workload", help="validate a JSONL workload")
    validate.add_argument("workload", type=Path)
    build = subparsers.add_parser("build-dataset", help="build a synthetic dataset bundle")
    build.add_argument("--config", type=Path, required=True)
    build.add_argument("--output-dir", type=Path, required=True)
    run = subparsers.add_parser("run", help="execute the MVP OpenAI Chat benchmark")
    run.add_argument("--workload", type=Path, required=True)
    run.add_argument("--endpoint", required=True)
    run.add_argument(
        "--model",
        required=True,
        help="model identifier for this run; workload records remain model-independent",
    )
    run.add_argument("--output-dir", type=Path, default=Path("results"))
    run.add_argument("--run-id", default=None)
    run.add_argument("--api-key-env", default="OPENAI_API_KEY")
    run.add_argument("--max-in-flight", type=int, default=128)
    run.add_argument("--connect-timeout", type=float, default=5.0)
    run.add_argument("--read-timeout", type=float, default=180.0)
    run.add_argument(
        "--tool-choice",
        choices=("workload", "none", "auto", "required"),
        default="workload",
        help="override tool choice for every request; 'workload' preserves each record",
    )
    run.add_argument("--engine", choices=("vllm", "vllm-ascend", "mindie"))
    run.add_argument("--metrics-endpoint", help="Prometheus endpoint, for example HOST/metrics")
    run.add_argument("--metrics-interval", type=float, default=1.0)
    run.add_argument("--output-format", choices=("table", "json"), default="table")
    return parser


def _validate(path: Path) -> int:
    requests = JsonlWorkloadSource(path).load()
    chains = {request.chain_id for request in requests}
    print(json.dumps({"valid": True, "requests": len(requests), "chains": len(chains)}))
    return 0


async def _run(args: argparse.Namespace) -> int:
    requests = JsonlWorkloadSource(args.workload).load()
    run_id = args.run_id or str(uuid4())
    output_directory = args.output_dir / run_id
    timeout = httpx.Timeout(
        connect=args.connect_timeout,
        read=args.read_timeout,
        write=args.read_timeout,
        pool=args.connect_timeout,
    )
    limits = httpx.Limits(
        max_connections=args.max_in_flight,
        max_keepalive_connections=args.max_in_flight,
    )
    async with httpx.AsyncClient(timeout=timeout, limits=limits) as client:
        adapter = OpenAIChatAdapter(client, api_key=os.getenv(args.api_key_env))
        target = RuntimeTarget(
            endpoint=args.endpoint,
            model=args.model,
            tool_choice=None if args.tool_choice == "workload" else args.tool_choice,
        )
        runner = MvpRunner(
            adapter,
            target,
            output_directory,
            args.max_in_flight,
            progress_callback=_ProgressPrinter(),
        )
        stop = asyncio.Event()
        monitor = None
        monitor_task = None
        if args.metrics_endpoint:
            if not args.engine:
                raise ValueError("--engine is required with --metrics-endpoint")
            engine_adapter = PrometheusEngineAdapter(client, args.engine, args.metrics_endpoint)
            monitor = EngineMetricsMonitor(
                engine_adapter,
                output_directory / "engine_metrics.jsonl",
                args.metrics_interval,
            )
            monitor_task = asyncio.create_task(monitor.run(run_id, stop))
        try:
            result = await runner.run(requests, run_id=run_id)
        finally:
            stop.set()
            if monitor_task:
                await monitor_task
        if monitor and monitor.errors:
            for warning in monitor.errors:
                print(f"warning: metrics collection: {warning}")
    if args.output_format == "json":
        print(json.dumps(to_primitive(result), ensure_ascii=False))
    else:
        receipt = json.loads((output_directory / "receipt.json").read_text(encoding="utf-8"))
        print(render_run_summary(receipt, result.output_directory))
    return 0 if result.failed_requests == 0 else 1


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    try:
        if args.command is None:
            parser.print_help()
            return 0
        if args.command == "validate-workload":
            return _validate(args.workload)
        if args.command == "build-dataset":
            result = build_dataset(load_build_config(args.config), args.output_dir)
            print(json.dumps(to_primitive(result), ensure_ascii=False))
            return 0
        if args.command == "run":
            return asyncio.run(_run(args))
        parser.error(f"unknown command: {args.command}")
    except (OSError, ValueError) as error:
        parser.exit(2, f"error: {error}\n")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

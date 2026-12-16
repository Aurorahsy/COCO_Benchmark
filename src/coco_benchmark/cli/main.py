from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from time import monotonic
from uuid import uuid4

import httpx
import yaml

from coco_benchmark import __version__
from coco_benchmark.config import load_request_profile
from coco_benchmark.config.connection import normalize_endpoint as _normalize_endpoint
from coco_benchmark.config.connection import resolve_api_key
from coco_benchmark.config.controls import cli_sla
from coco_benchmark.config.controls import thresholds as resolve_thresholds
from coco_benchmark.domain.common import content_hash, to_primitive
from coco_benchmark.domain.run import MeasurementWindow
from coco_benchmark.engines import EngineMetricsMonitor, PrometheusEngineAdapter
from coco_benchmark.metrics.offline import inspect_run
from coco_benchmark.protocols import OpenAIChatAdapter
from coco_benchmark.replay import MvpRunner, RuntimeTarget
from coco_benchmark.telemetry.pipeline import CaptureConfig
from coco_benchmark.workload import load_dataset_bundle
from coco_benchmark.workload.sources import JsonlWorkloadSource
from coco_benchmark.workload.synthetic import build_protocol_dataset, load_build_config
from coco_benchmark.workload.synthetic.quotas import plan_images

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
    studio = subparsers.add_parser("studio", help="configure and launch steady runs locally")
    studio.add_argument(
        "--follow-run", help="watch an existing steady run ID in the output directory"
    )
    studio.add_argument("--port", type=int, default=0)
    studio.add_argument("--output-dir", type=Path, default=Path("results"))
    preset = subparsers.add_parser("presets", help="list, search or copy steady YAML presets")
    preset.add_argument("query", nargs="?", default="")
    preset.add_argument("--save", type=Path)
    preset.add_argument(
        "--import", dest="import_path", type=Path, help="import a portable YAML with --name"
    )
    preset.add_argument("--name", help="local template name")
    keys = subparsers.add_parser("keys", help="manage endpoint-bound OS credentials")
    keys.add_argument("action", choices=("list", "save", "remove"), nargs="?", default="list")
    keys.add_argument("name", nargs="?")
    keys.add_argument("--owner", help="credential owner for save, or filter for list")
    url = keys.add_mutually_exclusive_group()
    url.add_argument("--endpoint")
    url.add_argument("--api-url")
    steady = subparsers.add_parser(
        "steady", help="preview or run continuous, paced or synchronized cache workloads"
    )
    steady.add_argument("preset", nargs="?")
    steady.add_argument("--config", type=Path)
    steady.add_argument("--model")
    steady.add_argument("--endpoint")
    steady.add_argument("--alias", help="saved tokenizer alias")
    credentials = steady.add_mutually_exclusive_group()
    credentials.add_argument("--key-profile", help="named OS credential")
    credentials.add_argument("--key-owner", help="use this owner's single key for the endpoint")
    steady.add_argument("--save-template", metavar="NAME", help="save a reusable local plan")
    steady.add_argument("--concurrency", type=int)
    steady.add_argument("--sla", type=Path, help="optional YAML threshold file")
    for field in (
        "ttft-ms",
        "tpot-ms",
        "e2e-ms",
        "inter-output-p99-ms",
        "ttft-p90-ms",
        "min-decode-tps",
        "min-goodput-ratio",
    ):
        steady.add_argument("--" + field, type=float)
    search = steady.add_mutually_exclusive_group()
    search.add_argument(
        "--max-step",
        type=int,
        help="adaptive SLA search starting at --concurrency, maximum increment",
    )
    search.add_argument("--search", metavar="1,2,4", help="legacy fixed concurrency levels")
    steady.add_argument(
        "--max-concurrency",
        type=int,
        help="optional adaptive search ceiling (defaults to workload budget)",
    )
    steady.add_argument(
        "--control-file",
        type=Path,
        help="watch a local YAML file for live concurrency and SLA updates",
    )
    steady.add_argument("--cache-retries", type=int)
    steady.add_argument(
        "--require-cache",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="also require per-request cache hits during adaptive SLA search",
    )
    # Accept retired flags so existing scripts run without issuing monitoring requests.
    steady.add_argument("--metrics-endpoint", help=argparse.SUPPRESS)
    steady.add_argument("--metrics-interval", type=float, help=argparse.SUPPRESS)
    steady.add_argument("--metrics-model", help=argparse.SUPPRESS)
    steady.add_argument("--dataset", type=Path)
    steady.add_argument("--fields", help="comma-separated text columns or dotted paths")
    for field in ("session-turns", "think-ms", "session-limit"):
        steady.add_argument("--" + field, type=int)
    steady.add_argument(
        "--texts-file", type=Path, help="UTF-8 text, one measurement prompt per line"
    )
    steady.add_argument(
        "--stages", help="increasing input percentages ending in 100, e.g. 50,75,100"
    )
    tools = steady.add_mutually_exclusive_group()
    tools.add_argument(
        "--auto-tools", action="store_true", help="generate synthetic tool calls and results"
    )
    tools.add_argument("--tool-context", type=Path, help="JSON containing tools and history")
    tools.add_argument(
        "--no-tools", action="store_true", help="remove tool definitions and history"
    )
    steady.add_argument(
        "--grow-tools",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="append one complete history block per stage",
    )
    steady.add_argument(
        "--schedule",
        choices=("continuous", "waves", "steady", "poisson"),
        help="refill each free slot (default), synchronize waves, or pace arrivals",
    )
    steady.add_argument("--rps", type=float, help="target requests/s for steady or poisson")
    steady.add_argument("--seed", type=int, help="Poisson arrival seed (default 42)")
    lengths = steady.add_mutually_exclusive_group()
    lengths.add_argument("--input-tokens", type=int, help="switch to fixed input length")
    lengths.add_argument(
        "--bucket",
        action="append",
        metavar="INPUT:WEIGHT[:OUTPUT]",
        help="repeat for mixed lengths, e.g. --bucket 512:0.7:128 --bucket 2048:0.3:32",
    )
    steady.add_argument("--max-output-tokens", type=int, help="override all output limits")
    size = steady.add_mutually_exclusive_group()
    size.add_argument("--total-requests", type=int, help="total including one warm-up per lane")
    size.add_argument("--rounds", type=int, help="measurement groups of concurrency requests")
    steady.add_argument(
        "--force-max",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="request ignore_eos and verify exact usage",
    )
    steady.add_argument("--execute", action="store_true", help="send inference requests")
    ui = subparsers.add_parser("ui", help="view a run or results directory locally")
    ui.add_argument("directory", type=Path, nargs="?", default=Path("results"))
    ui.add_argument("--port", type=int, default=0, help="loopback port (default: auto)")
    ui.add_argument("--export", type=Path, help="write a standalone HTML snapshot instead")
    for command in ("verify", "report"):
        offline = subparsers.add_parser(command, help=f"{command} a saved run offline")
        offline.add_argument("directory", type=Path)
    validate = subparsers.add_parser("validate-workload", help="validate a JSONL workload")
    validate.add_argument("workload", type=Path)
    images = subparsers.add_parser("plan-images", help="plan offline image slots without media")
    images.add_argument("--config", type=Path, required=True)
    images.add_argument("--include-assignments", action="store_true")
    build = subparsers.add_parser("build-dataset", help="build a protocol-bound dataset bundle")
    build.add_argument("protocol", choices=("openai-chat",))
    build.add_argument("--dataset-id", required=True)
    build.add_argument("--config", type=Path, required=True)
    build.add_argument("--output-dir", type=Path, required=True)
    run = subparsers.add_parser("run", help="execute the MVP OpenAI Chat benchmark")
    run.add_argument("server", nargs="?", help="host:port, base URL or /v1/chat/completions URL")
    run.add_argument("--api-url", help="exact Chat Completions URL (requires --model)")
    run.add_argument("protocol", choices=("openai-chat",))
    run.add_argument("--dataset", type=Path)
    run.add_argument("--dataset-id")
    run.add_argument("--request-config", type=Path)
    run.add_argument(
        "--model",
        help="served model ID; omitted when /v1/models returns exactly one model",
    )
    run.add_argument("--output-dir", type=Path, default=Path("results"))
    run.add_argument("--run-id", default=None)
    auth = run.add_mutually_exclusive_group()
    auth.add_argument(
        "--api-key-env", help="required key variable (default: optional OPENAI_API_KEY)"
    )
    auth.add_argument("--api-key-file", type=Path, help="read a single key from a local file")
    auth.add_argument("--ask-api-key", action="store_true", help="prompt without echo")
    auth.add_argument("--no-api-key", action="store_true", help="disable bearer authentication")
    run.add_argument("--max-in-flight", type=int, default=128)
    run.add_argument(
        "--candidates", type=int, help="extra prepared requests (default: max-in-flight)"
    )
    run.add_argument("--max-prepared-bytes", type=int, default=256 * 1024**2)
    run.add_argument("--max-in-flight-bytes", type=int, default=256 * 1024**2)
    run.add_argument("--wait-for-parent", action="store_true", help="wait for parent termination")
    run.add_argument("--event-queue-size", type=int, default=4096)
    run.add_argument("--event-batch-size", type=int, default=128)
    run.add_argument("--event-sample", choices=("full", "minimal"), default="full")
    run.add_argument("--warmup-ms", type=int, default=0)
    run.add_argument("--measure-ms", type=int, help="fixed measurement duration within the trace")
    run.add_argument("--drain-ms", type=int, help="extra SLA follow-up time (default: all)")
    sla = run.add_argument_group("SLA thresholds")
    sla.add_argument("--sla", type=Path, help="optional YAML threshold file")
    sla.add_argument("--e2e-ms", type=float)
    sla.add_argument("--inter-output-p99-ms", type=float)
    sla.add_argument("--ttft-ms", type=float, help="per request")
    sla.add_argument("--tpot-ms", type=float, help="per request")
    sla.add_argument("--min-decode-tps", type=float, help="per-request decode tokens/s")
    sla.add_argument(
        "--ttft-p90-ms", type=float, help="trace or window p90 among successful requests"
    )
    sla.add_argument(
        "--min-goodput-ratio", type=float, help="trace or window joint pass ratio (0..1)"
    )
    run.add_argument("--connect-timeout", type=float, default=5.0)
    run.add_argument("--read-timeout", type=float, default=180.0)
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
    if args.dataset is None or not args.dataset_id:
        raise ValueError(
            "--dataset and --dataset-id are required\n"
            f"Generate one first: coco-benchmark build-dataset {args.protocol} "
            "--dataset-id <id> --config <dataset.yaml> --output-dir <directory>"
        )
    window = None
    if args.measure_ms is not None:
        window = MeasurementWindow(args.measure_ms, args.warmup_ms, args.drain_ms)
    elif args.warmup_ms or args.drain_ms is not None:
        raise ValueError("--warmup-ms and --drain-ms require --measure-ms")
    if (args.server is None) == (args.api_url is None):
        raise ValueError("specify either server or --api-url")
    if args.api_url is not None and not args.model:
        raise ValueError("--api-url requires --model because the model discovery path is unknown")
    endpoint = _normalize_endpoint(
        args.server if args.api_url is None else args.api_url, exact=args.api_url is not None
    )
    thresholds = resolve_thresholds(cli_sla(args))
    bundle = load_dataset_bundle(args.dataset, args.dataset_id, args.protocol)
    requests = bundle.load_requests()
    request_profile = load_request_profile(args.request_config)
    run_id = args.run_id or str(uuid4())
    output_directory = args.output_dir / run_id
    api_key = resolve_api_key(
        env=args.api_key_env,
        file=args.api_key_file,
        prompt=args.ask_api_key,
        disabled=args.no_api_key,
    )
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
        adapter = OpenAIChatAdapter(client, api_key=api_key, exact_url=args.api_url is not None)
        model = args.model
        if model is None:
            models = await adapter.discover_models(endpoint)
            if len(models) != 1:
                choices = ", ".join(models)
                raise ValueError(f"multiple models are served ({choices}); select one with --model")
            model = models[0]
        target = RuntimeTarget(endpoint, model, request_profile)
        runner = MvpRunner(
            adapter,
            target,
            output_directory,
            args.max_in_flight,
            progress_callback=_ProgressPrinter(),
            candidates=args.candidates,
            max_prepared_bytes=args.max_prepared_bytes,
            max_in_flight_bytes=args.max_in_flight_bytes,
            wait_for_parent=args.wait_for_parent,
            capture=CaptureConfig(args.event_queue_size, args.event_batch_size, args.event_sample),
            thresholds=thresholds,
            window=window,
            run_metadata={
                "exact_api_url": args.api_url is not None,
                "dataset_id": bundle.dataset_id,
                "dataset_protocol": bundle.protocol,
                "request_schema": bundle.request_schema,
                "request_profile": to_primitive(request_profile),
                "request_profile_hash": content_hash(request_profile),
            },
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

        def start_monitor():
            nonlocal monitor_task
            if monitor:
                monitor_task = asyncio.create_task(monitor.run(run_id, stop))

        try:
            result = await runner.run(requests, run_id=run_id, on_prepared=start_monitor)
        finally:
            stop.set()
            if monitor_task:
                await monitor_task
        if monitor and monitor.errors:
            for warning in monitor.errors:
                print(f"warning: metrics collection: {warning}", file=sys.stderr)
    receipt = json.loads((output_directory / "receipt.json").read_text(encoding="utf-8"))
    if args.output_format == "json":
        print(
            json.dumps(
                {
                    **to_primitive(result),
                    "throughput": receipt["throughput"],
                    "sla": receipt["sla"],
                    "measurement": receipt["measurement"],
                },
                ensure_ascii=False,
            )
        )
    else:
        print(render_run_summary(receipt, result.output_directory))
    if window:
        return 0 if receipt["measurement"]["passed"] else 1
    gates = receipt["sla"]["window_checks"]
    return 0 if not result.failed_requests and all(v == "pass" for v in gates.values()) else 1


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    try:
        if args.command is None:
            parser.print_help()
            return 0
        if args.command == "studio":
            from coco_benchmark.ui.server import view

            view(args.output_dir, args.port, None, studio=True, follow_run=args.follow_run)
            return 0
        if args.command in ("presets", "steady", "keys"):
            from coco_benchmark.steady import cli

            return cli(args)
        if args.command == "ui":
            from coco_benchmark.ui.server import view

            view(args.directory, args.port, args.export)
            return 0
        if args.command in ("verify", "report"):
            audit = inspect_run(args.directory)
            if args.command == "verify":
                del audit["report"]
            print(json.dumps(audit, ensure_ascii=False, indent=2))
            return {"verified": 0, "invalid": 1, "partial": 3}[audit["status"]]
        if args.command == "validate-workload":
            return _validate(args.workload)
        if args.command == "plan-images":
            plan = plan_images(load_build_config(args.config))
            if not args.include_assignments:
                del plan["assignments"]
            print(json.dumps(plan))
            return 0
        if args.command == "build-dataset":
            result = build_protocol_dataset(
                load_build_config(args.config),
                args.output_dir,
                args.protocol,
                args.dataset_id,
            )
            print(json.dumps(to_primitive(result), ensure_ascii=False))
            return 0
        if args.command == "run":
            return asyncio.run(_run(args))
        parser.error(f"unknown command: {args.command}")
    except (OSError, KeyError, TypeError, ValueError, httpx.HTTPError, yaml.YAMLError) as error:
        parser.exit(2, f"error: {error}\n")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

"""Build once, then explicitly execute the same validated inputs from CLI or Web."""

import asyncio
import json
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import uuid4

import httpx
import yaml

from coco_benchmark.config.connection import resolve_api_key
from coco_benchmark.config.steady import Experiment, prepare, presets
from coco_benchmark.domain.request import RequestProfile, SamplingIntent
from coco_benchmark.metrics.offline import inspect_run
from coco_benchmark.protocols import OpenAIChatAdapter
from coco_benchmark.replay import MvpRunner, RuntimeTarget
from coco_benchmark.workload.synthetic.steady import build_waves


async def execute(exp: Experiment, specs, key, *, transport=None):
    @asynccontextmanager
    async def connect():
        async with httpx.AsyncClient(transport=transport, timeout=120, trust_env=False) as client:
            yield OpenAIChatAdapter(client, key, exact_url=exp.exact)

    run_id = str(uuid4())
    path = exp.output / run_id
    target = RuntimeTarget(
        exp.endpoint, exp.model, RequestProfile(SamplingIntent(exp.plan.max_output_tokens))
    )
    async with connect() as adapter:
        runner = MvpRunner(
            adapter,
            target,
            path,
            max_in_flight=exp.plan.concurrency,
            steady=exp.plan,
            lane_factory=connect,
            run_metadata={"tokenizer": exp.tokenizer.fingerprint, "exact_api_url": exp.exact},
        )
        await runner.run(specs, run_id)
    audit = inspect_run(path)
    if audit["status"] != "verified":
        raise ValueError("steady report verification failed")
    return dict(run_id=run_id, **audit["report"]["sla"]["steady"])


def cli(args):
    available = presets()
    if args.command == "presets":
        if args.save:
            if args.query not in available:
                raise ValueError("specify the exact preset name to save")
            with args.save.open("x", encoding="utf-8") as f:
                yaml.safe_dump(available[args.query], f, allow_unicode=True, sort_keys=False)
            print(args.save)
            return 0
        for name, raw in presets(args.query).items():
            print(f"{name:12} {raw['description']}  {raw['model']}")
        return 0
    base = Path.cwd()
    if args.config:
        raw = yaml.safe_load(args.config.read_text("utf-8"))
        base = args.config.resolve().parent
        if args.preset:
            raise ValueError("choose a preset or --config")
    else:
        raw = available.get(args.preset or "smoke")
        if raw is None:
            raise ValueError("unknown preset. Search with coco-benchmark presets")
    if not isinstance(raw, dict):
        raise TypeError("expected YAML mapping")
    if args.endpoint:
        raw.pop("api_url", None)
        raw["endpoint"] = args.endpoint
        # A changed host must not inherit a credential reference from a saved plan.
        raw["auth"] = {"prompt": True}
    if args.model:
        raw["model"] = args.model
    if args.alias:
        raw["tokenizer"] = {"alias": args.alias}
    exp = prepare(raw, base)
    specs = build_waves(exp.plan, exp.tokenizer, exp.context)
    print(json.dumps(exp.preview(specs), ensure_ascii=False, indent=2), flush=True)
    if not args.execute:
        print("预览完成。加 --execute 才会请求推理服务。")
        return 0
    key = resolve_api_key(**exp.auth)
    result = asyncio.run(execute(exp, specs, key))
    print(json.dumps(result, indent=2))
    print(exp.output / result["run_id"])
    return {"pass": 0, "fail": 1, "unknown": 3}[result["decision"]]

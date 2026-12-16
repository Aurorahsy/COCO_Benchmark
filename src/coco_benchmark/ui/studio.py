"""Loopback studio. Only an explicit, single-use preview can start a run."""

import asyncio
import json
from importlib.resources import files
from secrets import token_urlsafe
from threading import Lock, Thread
from uuid import uuid4

import yaml

from coco_benchmark.config.profiles import (
    credential_catalog,
    get_key,
    profiles,
    save_key,
    target_url,
    valid_key,
)
from coco_benchmark.config.steady import aliases, prepare, presets, save_alias
from coco_benchmark.config.templates import (
    import_yaml,
    is_builtin,
    portable,
    save_template,
)
from coco_benchmark.metrics.live import LiveMetrics
from coco_benchmark.metrics.steady import SteadyPlan
from coco_benchmark.steady import build_waves, execute

from .follow import FollowRun


def studio_page():
    assets = files("coco_benchmark.ui")
    html = assets.joinpath("studio.html").read_text("utf-8")
    return (
        html.replace("/*STYLE*/", assets.joinpath("style.css").read_text("utf-8"))
        .replace("/*JS*/", assets.joinpath("studio.js").read_text("utf-8"))
        .encode()
    )


class Studio:
    def __init__(self, root, paths, *, follow_run=None):
        self.root = root.resolve()
        self.paths = paths
        self.follow = FollowRun(self.root, follow_run) if follow_run else None
        self.pending = None
        self.lock = Lock()
        self.job = None
        self.metrics = None

    def status(self):
        with self.lock:
            if self.job is None:
                if self.follow:
                    try:
                        return self.follow.status(self.paths)
                    except (ValueError, TypeError, KeyError, OSError, OverflowError):
                        self.follow = None
                        return {"state": "idle", "message": "无法继续跟踪，请检查结果文件。"}
                return {"state": "idle"}
            return {**self.job, **self.metrics.snapshot()}

    def run(self, exp, specs, key):
        try:
            result = asyncio.run(execute(exp, specs, key, live=self.metrics))
            with self.lock:
                self.paths.append(self.root / result["run_id"])
                self.job.update(
                    state="finished", index=len(self.paths) - 1, decision=result["decision"]
                )
        except Exception:  # noqa: BLE001 - only sanitized state is returned to the browser
            with self.lock:
                self.job.update(
                    state="failed",
                    message="执行中断，未生成已核验的报告。请检查本地结果目录与服务配置。",
                )

    def post(self, route, body):
        if route == "/distribution":
            return SteadyPlan.from_load(body).distribution()
        if route == "/status":
            return self.status()
        if route == "/stop":
            with self.lock:
                if (
                    not self.job
                    or not isinstance(body, dict)
                    or body.get("job_id") != self.job["job_id"]
                ):
                    raise ValueError("任务已变更或仅可只读跟踪，请刷新确认当前任务")
                if self.job["state"] == "running":
                    self.metrics.request_stop()
                return {**self.job, **self.metrics.snapshot()}
        if not self.lock.acquire(blocking=False):
            raise ValueError("已有任务正在处理，请稍后再试")
        try:
            return self.action(route, body)
        finally:
            self.lock.release()

    def action(self, route, body):
        if not isinstance(body, dict):
            raise TypeError("invalid request")
        if route == "/options":
            items = presets()
            catalog = credential_catalog()
            return {
                "presets": items,
                "saved": [name for name in items if not is_builtin(name)],
                "aliases": aliases(),
                "profiles": {name: info["endpoint"] for name, info in catalog.items()},
                "owners": {name: info["owner"] for name, info in catalog.items()},
            }
        if self.job and self.job["state"] == "running":
            raise ValueError("已有压测正在进行，请等待完成")
        if route == "/import":
            return import_yaml(body["yaml"])
        if route == "/template":
            if "key" in body:
                raise ValueError("请使用属主密钥单独保存 API Key")
            return save_template(body["name"], body["config"])
        if route == "/key":
            save_key(body["name"], target_url(body["target"]), body["key"], owner=body.get("owner"))
            return profiles()
        if route == "/alias":
            return save_alias(body["name"], body["repo"])
        if route == "/preview":
            self.pending = None
            body = portable(body)
            exp = prepare({**body, "output_dir": str(self.root)})
            specs = build_waves(exp.plan, exp.tokenizer, exp.context)
            ticket = token_urlsafe(24)
            self.pending = ticket, exp, specs
            return dict(
                **exp.preview(specs),
                ticket=ticket,
                yaml=yaml.safe_dump(body, allow_unicode=True, sort_keys=False),
            )
        if route == "/execute":
            if not self.pending or body.get("ticket") != self.pending[0]:
                raise ValueError("预览已过期，请重新校验")
            _, exp, specs = self.pending
            if "profile" in exp.auth:
                key = get_key(exp.auth["profile"], exp.preview()["endpoint"])
            elif exp.auth.get("disabled"):
                key = None
            else:
                key = valid_key(body.get("key"))
            self.pending = None
            self.follow = None
            self.metrics = LiveMetrics(exp.plan)
            self.job = {
                "job_id": uuid4().hex,
                "state": "running",
                "model": exp.model,
                "distribution": exp.plan.distribution()["distribution"]
                if exp.plan.buckets
                else None,
                "input_tokens": None if exp.plan.buckets else exp.plan.input_tokens,
                "max_output_tokens": None if exp.plan.buckets else exp.plan.max_output_tokens,
                "force_max": exp.plan.force_max,
            }
            try:
                Thread(
                    target=self.run, args=(exp, specs, key), name="coco-studio-run", daemon=False
                ).start()
            except RuntimeError:
                self.job = None
                raise ValueError("无法启动任务，请重新校验") from None
            return dict(self.job)
        raise ValueError("unknown action")


def handle_post(handler, studio):
    host = f"127.0.0.1:{handler.server.server_port}"
    if (
        handler.headers.get("Host") != host
        or handler.headers.get("Origin") != "http://" + host
        or handler.headers.get("Content-Type") != "application/json"
        or "Transfer-Encoding" in handler.headers
    ):
        handler.send_error(403)
        return
    try:
        size = int(handler.headers.get("Content-Length", "0"))
        if not 0 < size <= 262144:
            raise ValueError("invalid request size")
        body = json.loads(handler.rfile.read(size))
        result = studio.post(handler.path, body)
    except ValueError as exc:
        result = {"error": str(exc)[:240]}
    except Exception:  # noqa: BLE001 - never expose backend details across HTTP
        result = {"error": "请检查配置、仓库访问权限和 tokenizer 聊天模板"}
    handler.reply(json.dumps(result).encode())

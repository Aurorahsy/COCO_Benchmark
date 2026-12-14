"""Loopback studio. Only an explicit, single-use preview can start a run."""

import asyncio
import json
from importlib.resources import files
from secrets import token_urlsafe
from threading import Lock

import yaml

from coco_benchmark.config.steady import aliases, prepare, presets, save_alias
from coco_benchmark.steady import build_waves, execute


def studio_page():
    assets = files("coco_benchmark.ui")
    html = assets.joinpath("studio.html").read_text("utf-8")
    return (
        html.replace("/*STYLE*/", assets.joinpath("style.css").read_text("utf-8"))
        .replace("/*JS*/", assets.joinpath("studio.js").read_text("utf-8"))
        .encode()
    )


class Studio:
    def __init__(self, root, paths):
        self.root = root.resolve()
        self.paths = paths
        self.pending = None
        self.lock = Lock()

    def post(self, route, body):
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
            return {"presets": presets(), "aliases": aliases()}
        if route == "/alias":
            return save_alias(body["name"], body["repo"])
        if route == "/preview":
            self.pending = None
            if set(body) - {"endpoint", "api_url", "model", "tokenizer", "load", "context"}:
                raise ValueError("invalid browser config")
            tok = body["tokenizer"]
            if not isinstance(tok, dict) or set(tok) - {"alias", "repo", "simple", "body_only"}:
                raise ValueError("use a repository, saved alias or development tokenizer")
            exp = prepare({**body, "output_dir": str(self.root)})
            specs = build_waves(exp.plan, exp.tokenizer, exp.context)
            ticket = token_urlsafe(24)
            self.pending = ticket, exp, specs
            return dict(
                **exp.preview(specs),
                ticket=ticket,
                yaml=yaml.safe_dump(
                    {**body, "auth": {"prompt": True}}, allow_unicode=True, sort_keys=False
                ),
            )
        if route == "/execute":
            if not self.pending or body.get("ticket") != self.pending[0]:
                raise ValueError("预览已过期，请重新校验")
            _, exp, specs = self.pending
            key = body.get("key")
            if body.get("anonymous") is True:
                key = None
            elif (
                not isinstance(key, str)
                or not key
                or not key.isascii()
                or not key.isprintable()
                or any(c.isspace() for c in key)
            ):
                raise ValueError("请填写有效的 API Key 或选择匿名访问")
            self.pending = None
            try:
                result = asyncio.run(execute(exp, specs, key))
            except Exception:  # noqa: BLE001 - never expose backend details across HTTP
                raise ValueError("执行中断，请检查本地结果目录与服务配置") from None
            self.paths.append(self.root / result["run_id"])
            return {"index": len(self.paths) - 1, "decision": result["decision"]}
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
        if not 0 < size <= 16384:
            raise ValueError("invalid request size")
        body = json.loads(handler.rfile.read(size))
        result = studio.post(handler.path, body)
    except ValueError as exc:
        result = {"error": str(exc)[:240]}
    except Exception:  # noqa: BLE001 - never expose backend details across HTTP
        result = {"error": "请检查配置、仓库访问权限和 tokenizer 聊天模板"}
    handler.reply(json.dumps(result).encode())

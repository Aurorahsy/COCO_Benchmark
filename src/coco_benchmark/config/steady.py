"""Shared YAML and browser configuration. The inference key is never a config field."""

import json
import re
from dataclasses import asdict, dataclass
from importlib.resources import files
from pathlib import Path
from urllib.parse import urlsplit
from uuid import uuid4

import yaml

from coco_benchmark.metrics.steady import SteadyPlan
from coco_benchmark.workload.synthetic.composition import composition
from coco_benchmark.workload.tokenization import HuggingFaceTokenizer, SimpleTokenizer

from .connection import normalize_endpoint
from .controls import Controls, controls, dataset_config
from .profiles import TEMPLATE_DIR, check_profile, profile_for_owner, validate_name

SILICON = "https://api.siliconflow.cn/v1"
HUB = "https://huggingface.co"
REGISTRY = Path(".private/tokenizers.yaml")
PRESETS = files("coco_benchmark.config").joinpath("presets")


def presets(query=""):
    items = {}
    for entry in sorted(PRESETS.iterdir(), key=lambda p: p.name):
        if entry.name.endswith(".yaml"):
            raw = yaml.safe_load(entry.read_text("utf-8"))
            name = entry.name[:-5]
            if (
                query.casefold()
                in (name + " " + raw["description"] + " " + raw["model"]).casefold()
            ):
                items[name] = raw
    from .templates import import_yaml

    for p in sorted(TEMPLATE_DIR.glob("*.yaml")):
        if p.is_symlink() or not p.is_file():
            continue
        try:
            name = validate_name(p.stem)
            raw = import_yaml(p.read_text("utf-8"))
        except (OSError, ValueError, TypeError, RecursionError):
            # A damaged local file must not hide the other presets.
            continue
        raw["description"] = name
        # Do not silently reuse credentials referenced by older saved workloads.
        if "profile" in raw["auth"] or "owner" in raw["auth"]:
            raw["auth"] = {"prompt": True}
        if name not in items and query.casefold() in (name + " " + raw["model"]).casefold():
            items[name] = raw
    return items


def source(value):
    if not isinstance(value, str):
        raise TypeError("expected tokenizer repository URL or owner/model")
    value = value.strip().rstrip("/")
    if "://" in value:
        url = urlsplit(normalize_endpoint(value, exact=True))
        if url.scheme != "https" or not url.path.startswith("/"):
            raise ValueError("use an HTTPS repository link")
        hub = f"https://{url.netloc}"
        repo = url.path[1:]
    else:
        hub, repo = HUB, value
    if not re.fullmatch(r"[\w-][\w.-]*/[\w-][\w.-]*", repo) or ".." in repo:
        raise ValueError("expected tokenizer repository root owner/model")
    return hub, repo


def aliases(path=REGISTRY):
    if not path.exists():
        return {}
    result = yaml.safe_load(path.read_text("utf-8"))
    if not isinstance(result, dict):
        raise TypeError("invalid tokenizer alias file")
    return {k: "/".join(source(v)) for k, v in result.items()}


def save_alias(name, url, path=REGISTRY):
    if not isinstance(name, str) or not re.fullmatch(r"[\w-]{1,48}", name):
        raise ValueError("alias must be 1–48 letters, digits, _ or -")
    mapping = aliases(path)
    link = "/".join(source(url))
    if name in mapping and mapping[name] != link:
        raise ValueError("alias already in use")
    mapping[name] = link
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(str(uuid4()) + ".tmp")
    tmp.write_text(yaml.safe_dump(mapping, allow_unicode=True), "utf-8")
    tmp.replace(path)
    return mapping


class BodyTokenizer:
    """Explicit fallback for a standalone tokenizer.json without a chat template."""

    production_grade = False

    def __init__(self, path):
        from hashlib import sha256

        from tokenizers import Tokenizer

        if path.is_dir():
            path = path / "tokenizer.json"
        self.fingerprint = "body-only:" + sha256(path.read_bytes()).hexdigest()[:16]
        self.codec = Tokenizer.from_file(str(path))
        self.codec.no_padding()
        self.codec.no_truncation()

    def token_ids(self, messages, tools):
        return self.codec.encode(messages[0]["content"], add_special_tokens=False).ids

    def count_request(self, messages, tools):
        return len(self.token_ids(messages, tools))


def _path(base, value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("expected a nonempty path")
    return (base / Path(value).expanduser()).resolve()


def load_tokenizer(cfg, base):
    if not isinstance(cfg, dict) or set(cfg) - {
        "alias",
        "repo",
        "path",
        "endpoint",
        "revision",
        "cache_dir",
        "body_only",
        "template_path",
        "simple",
    }:
        raise ValueError("invalid tokenizer fields")
    if cfg == {"simple": True}:
        return SimpleTokenizer()
    if sum(k in cfg for k in ("path", "repo", "alias")) != 1 or "simple" in cfg:
        raise ValueError("choose one tokenizer path, repo or alias")
    if type(cfg.get("body_only", False)) is not bool:
        raise ValueError("body_only must be boolean")
    template_path = _path(base, cfg["template_path"]) if "template_path" in cfg else None
    if template_path and cfg.get("body_only"):
        raise ValueError("template_path conflicts with body_only")
    hub = None
    if "path" in cfg:
        if set(cfg) - {"path", "body_only", "template_path"}:
            raise ValueError("local tokenizer cannot use remote options")
        path = _path(base, cfg["path"])
        identity = "local:" + path.name
    else:
        from huggingface_hub import snapshot_download

        value = cfg.get("repo")
        if "alias" in cfg:
            value = aliases().get(cfg["alias"])
            if not value:
                raise ValueError("unknown tokenizer alias")
        endpoint, repo = source(value)
        if "endpoint" in cfg:
            endpoint = normalize_endpoint(cfg["endpoint"], exact=True).rstrip("/")
        cache = _path(base, cfg["cache_dir"]) if "cache_dir" in cfg else None
        hub = {"endpoint": endpoint, "cache_dir": cache}
        path = Path(
            snapshot_download(
                repo_id=repo,
                endpoint=endpoint,
                cache_dir=cache,
                revision=cfg.get("revision"),
                token=False,
                allow_patterns=[
                    "config.json",
                    "tokenizer.json",
                    "tokenizer_config.json",
                    "special_tokens_map.json",
                    "added_tokens.json",
                    "tokenizer.model",
                    "spiece.model",
                    "vocab.json",
                    "vocab.txt",
                    "merges.txt",
                    "chat_template.jinja",
                    "chat_templates/*.jinja",
                    "additional_chat_templates/*.jinja",
                    "*.tiktoken",
                ],
            )
        )
        identity = f"{repo}@{path.name}"
    if cfg.get("body_only"):
        return BodyTokenizer(path)
    return HuggingFaceTokenizer(
        str(path),
        fingerprint_id=identity,
        local_files_only=True,
        template_path=template_path,
        template_hub=hub,
    )


@dataclass
class Experiment:
    endpoint: str
    exact: bool
    model: str
    plan: SteadyPlan
    tokenizer: object
    output: Path
    auth: dict
    context: dict
    controls: Controls

    def preview(self, specs=()):
        deltas = [int(r.workload_tags["context_delta_tokens"]) for r in specs]
        counts = [int(r.workload_tags["history_calls"]) for r in specs]
        distribution = self.plan.distribution()
        if self.plan.stages and specs:
            by_stage = dict(zip(self.plan.assignments, counts, strict=True))
            for row in distribution["distribution"]:
                row["history_calls"] = by_stage[row["maximum"], row["stage"]]
        return {
            "sla": asdict(self.controls.sla),
            "sla_source": "client",
            "require_cache": self.controls.require_cache,
            "budget": self.controls.bounds(self.plan),
            "text_rows": len(self.context.get("texts", [])),
            "grow_tools": self.context.get("grow", False),
            **({"history_call_range": [min(counts), max(counts)]} if counts else {}),
            **({"context_delta_tokens": [min(deltas), max(deltas)]} if deltas else {}),
            "endpoint": self.endpoint if self.exact else self.endpoint + "/v1/chat/completions",
            "model": self.model,
            "plan": self.plan.settings(),
            "tokenizer": self.tokenizer.fingerprint,
            "counting_mode": getattr(
                self.tokenizer,
                "counting_mode",
                "仅正文（不含模板）" if isinstance(self.tokenizer, BodyTokenizer) else "开发词表",
            ),
            "shared": self.plan.shared,
            "tools": len(self.context["tools"]),
            "history_calls": sum(len(m.get("tool_calls", [])) for m in self.context["history"]),
            "total": self.plan.total,
            **distribution,
        }


def prepare(raw, base=Path(".")):
    if not isinstance(raw, dict) or set(raw) - {
        "context",
        "texts",
        "dataset",
        "sla",
        "search",
        "cache_retries",
        "metrics",
        "description",
        "endpoint",
        "api_url",
        "model",
        "tokenizer",
        "load",
        "output_dir",
        "auth",
    }:
        raise ValueError("invalid configuration fields")
    if "endpoint" in raw and "api_url" in raw:
        raise ValueError("choose endpoint or api_url")
    exact = "api_url" in raw
    url = raw.get("api_url" if exact else "endpoint", SILICON)
    if not isinstance(url, str) or "\\" in url:
        raise ValueError("invalid API URL")
    endpoint = normalize_endpoint(url, exact=exact)
    model = raw.get("model")
    if not isinstance(model, str) or not model.strip() or not model.isprintable():
        raise ValueError("model is required")
    auth = raw.get("auth", {"prompt": True})
    if (
        not isinstance(auth, dict)
        or len(auth) != 1
        or set(auth) - {"env", "file", "prompt", "disabled", "profile", "owner"}
    ):
        raise ValueError("choose auth.env, file, prompt, owner, profile or disabled")
    url = endpoint if exact else endpoint + "/v1/chat/completions"
    if "owner" in auth:
        auth = {"profile": profile_for_owner(auth["owner"], url)}
    if "profile" in auth:
        check_profile(auth["profile"], url)
    elif "file" in auth:
        auth = {"file": _path(base, auth["file"])}
    elif "env" in auth:
        if not isinstance(auth["env"], str) or not auth["env"]:
            raise ValueError("expected environment variable name")
    elif next(iter(auth.values())) is not True:
        raise ValueError("prompt or disabled must be true")
    plan = SteadyPlan.from_load(raw.get("load", {}))
    raw = dataset_config(raw, base)
    options = controls(raw, plan)
    plan = options.plans(plan)[0]
    context = composition(raw, plan)
    output = _path(base, raw.get("output_dir", "results"))
    try:
        tokenizer = load_tokenizer(raw.get("tokenizer"), base)
    except ImportError:
        raise ValueError("install coco-benchmark[tokenizers]") from None
    except (OSError, RuntimeError, json.JSONDecodeError) as e:
        raise ValueError("cannot load tokenizer. Check repository, revision and local files") from e
    if (plan.session_turns > 1 or context.get("tools") or context.get("history")) and isinstance(
        tokenizer, BodyTokenizer
    ):
        raise ValueError("仅正文模式无法统计工具和历史消息，请改用完整聊天模板。")
    return Experiment(
        endpoint, exact, model.strip(), plan, tokenizer, output, auth, context, options
    )

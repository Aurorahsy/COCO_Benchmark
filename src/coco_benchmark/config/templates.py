"""Portable, declarative Studio templates. Never honor CLI file or env access in Web."""

import json

import yaml

from coco_benchmark.metrics.steady import SteadyPlan
from coco_benchmark.workload.synthetic.composition import composition

from .controls import controls
from .profiles import TEMPLATE_DIR, target_url, validate_name
from .steady import PRESETS, SILICON, presets, source


def portable(raw):
    if not isinstance(raw, dict) or set(raw) - {
        "endpoint",
        "api_url",
        "model",
        "tokenizer",
        "context",
        "texts",
        "sla",
        "search",
        "cache_retries",
        "metrics",
        "load",
        "auth",
        "description",
    }:
        raise ValueError("仅支持工作台 YAML。请移除明文密钥、输出目录和其他非模板字段。")
    cfg = dict(raw)
    cfg.pop("metrics", None)  # Retired server sampling is never carried into a new job.
    if "description" in cfg and not isinstance(cfg["description"], str):
        raise ValueError("模板说明须为文本")
    if "api_url" not in cfg:
        cfg.setdefault("endpoint", SILICON)
    target_url(cfg)
    if not isinstance(cfg.get("model"), str) or not cfg["model"].strip():
        raise ValueError("请填写模型名称")
    tok = cfg.get("tokenizer")
    if not isinstance(tok, dict) or set(tok) - {"repo", "alias", "simple", "body_only"}:
        raise ValueError(
            "Web 模板仅支持仓库 (repository)、别名或开发词表，本地路径等高级参数请使用 CLI --config"
        )
    if tok != {"simple": True} or tok.get("simple") is not True:
        if (
            ("alias" in tok) == ("repo" in tok)
            or "simple" in tok
            or type(tok.get("body_only", False)) is not bool
        ):
            raise ValueError("请选择唯一的词表来源")
        if "repo" in tok:
            source(tok["repo"])
        else:
            validate_name(tok["alias"])
    auth = cfg.get("auth", {"prompt": True})
    if not isinstance(auth, dict) or len(auth) != 1:
        raise ValueError("请选择一种认证方式")
    if "profile" in auth or "owner" in auth:
        validate_name(next(iter(auth.values())))
    elif auth.get("prompt") is not True and auth.get("disabled") is not True:
        raise ValueError("仅支持临时输入、属主、密钥名称或匿名访问")
    cfg["auth"] = auth
    load = cfg.get("load", {})
    if not isinstance(load, dict):
        raise TypeError("load must be a mapping")
    plan = SteadyPlan.from_load(load)
    settings = plan.settings()
    if not plan.paced:
        settings.pop("requests_per_second")
        settings.pop("seed")
    settings.pop("rounds" if plan.total_requests is not None else "total_requests")
    cfg["load"] = settings
    options = controls(cfg, plan)
    composition(cfg, options.plans(plan)[0])
    if len(json.dumps(cfg, ensure_ascii=False, allow_nan=False).encode()) > 131072:
        raise ValueError("模板过大")
    return cfg


def import_yaml(text):
    try:
        if any(isinstance(t, yaml.tokens.AliasToken) for t in yaml.scan(text)):
            raise ValueError("导入模板不支持 YAML 引用")
        return portable(yaml.safe_load(text))
    except yaml.YAMLError:
        raise ValueError("YAML 格式有误，请检查缩进与字段") from None


def is_builtin(name):
    return PRESETS.joinpath(validate_name(name) + ".yaml").is_file()


def save_template(name, raw):
    validate_name(name)
    cfg = portable(raw)
    if name in presets():
        raise ValueError("模板名称已存在，请另存为新名称")
    TEMPLATE_DIR.mkdir(parents=True, exist_ok=True)
    cfg["description"] = name
    # A reusable workload must never select a person's credential.
    cfg.pop("auth")
    with (TEMPLATE_DIR / (name + ".yaml")).open("x", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
    return cfg

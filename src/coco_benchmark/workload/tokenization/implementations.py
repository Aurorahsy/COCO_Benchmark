from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from typing import Any

from coco_benchmark.domain.chat import tool_calls, tool_schema

from . import deepseek_v4


class SimpleTokenizer:
    """Deterministic development tokenizer; never represents a deployed model."""

    _pattern = re.compile(r"\w+|[^\w\s]", re.UNICODE)

    @property
    def fingerprint(self) -> str:
        return "simple-regex:v1"

    @property
    def production_grade(self) -> bool:
        return False

    def _lexemes(self, messages, tools) -> list[str]:
        rendered = json.dumps(
            {"messages": messages, "tools": [tool_schema(t) for t in tools]},
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        return self._pattern.findall(rendered)

    def count_request(self, messages, tools) -> int:
        return len(self._lexemes(messages, tools))

    def token_ids(self, messages, tools) -> list[int]:
        # Each regex lexeme has one deterministic development ID.
        return [
            int.from_bytes(word.encode("utf-8"), "big") for word in self._lexemes(messages, tools)
        ]


class HuggingFaceTokenizer:
    def __init__(
        self,
        model: str,
        revision: str | None = None,
        *,
        fingerprint_id: str | None = None,
        trust_remote_code: bool = False,
        local_files_only: bool = False,
        template_path: Path | None = None,
        template_hub: dict | None = None,
    ) -> None:
        try:
            from transformers import AutoTokenizer
        except ImportError as error:
            raise RuntimeError(
                "Hugging Face tokenization requires: pip install 'coco-benchmark[tokenizers]'"
            ) from error
        self._checked_layouts = set()
        self._model = model
        self._revision = revision
        self._tokenizer = AutoTokenizer.from_pretrained(
            model,
            revision=revision,
            trust_remote_code=trust_remote_code,
            local_files_only=local_files_only,
        )
        if template_path is not None:
            self._tokenizer.chat_template = template_path.read_text("utf-8")
        template = self._tokenizer.chat_template or ""
        vocab = self._tokenizer.get_vocab() if hasattr(self._tokenizer, "get_vocab") else {}
        self._v4 = None
        self.counting_mode = "仓库聊天模板" if template_path is None else "本地聊天模板"
        if not template or (isinstance(template, str) and not template.strip()):
            if template_path is not None or not deepseek_v4.matches(model, vocab):
                raise ValueError(
                    "该词表缺少聊天模板。请选择带模板的 Instruct 仓库，或在 YAML 中设置 tokenizer.template_path。无工具和历史时可显式选择仅正文计数。"
                )
            if not local_files_only and template_hub is None:
                template_hub = {}
            self._v4 = deepseek_v4.V4Chat(model, template_hub)
            template = "deepseek-v4-chat:v1:" + deepseek_v4.DIGEST
            self.counting_mode = "DeepSeek V4 · Chat 非思考模式（本地估算）"
        identity_bytes = json.dumps([template, vocab], sort_keys=True).encode("utf-8")
        digest = sha256(identity_bytes).hexdigest()[:16]
        identity = fingerprint_id or model
        if self._v4:
            identity += ":deepseek-v4-chat-v1"
        self._fingerprint = f"huggingface:{identity}:{revision or 'default'}:{digest}"

    @property
    def fingerprint(self) -> str:
        return self._fingerprint

    @property
    def production_grade(self) -> bool:
        return self._v4 is None

    def count_request(self, messages, tools) -> int:
        return len(self.token_ids(messages, tools))

    def token_ids(
        self,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]],
    ) -> list[int]:
        if getattr(self, "_v4", None) is not None:
            prompt = self._v4.render(messages, tools)
            return self._tokenizer.encode(prompt, add_special_tokens=False)
        kwargs: dict[str, Any] = {
            "tokenize": True,
            "add_generation_prompt": True,
        }
        if tools:
            kwargs["tools"] = [tool_schema(t) for t in tools]
        messages = [
            {**m, "tool_calls": tool_calls(m["tool_calls"], template=True)}
            if m.get("tool_calls")
            else m
            for m in messages
        ]
        layout = (len(tools), tuple((m["role"], len(m.get("tool_calls", []))) for m in messages))
        if layout not in self._checked_layouts and (
            tools or any(m.get("tool_calls") for m in messages)
        ):
            self._verify_tools(messages, kwargs.get("tools", []))
            self._checked_layouts.add(layout)
        token_ids = self._tokenizer.apply_chat_template(list(messages), **kwargs)
        if isinstance(token_ids, Mapping):
            token_ids = token_ids["input_ids"]
        return list(token_ids)

    def _verify_tools(self, messages, tools):
        # A template can silently discard calls even when it accepts a tools argument.
        history = deepcopy(messages)
        schemas = deepcopy(tools)

        def render():
            return self._tokenizer.apply_chat_template(
                history, tools=schemas or None, tokenize=False, add_generation_prompt=True
            )

        baseline = render()

        def probe(obj, key, value):
            saved = obj[key]
            obj[key] = value
            if render() == baseline:
                raise ValueError(f"chat template ignores tool {key}")
            obj[key] = saved

        for schema in schemas:
            fn = schema["function"]
            probe(fn, "name", fn["name"] + "_coco_probe")
        for m in history:
            if m["role"] == "tool":
                probe(m, "content", m["content"] + " coco_probe")
            for call in m.get("tool_calls", []):
                fn = call["function"]
                probe(fn, "name", fn["name"] + "_coco_probe")
                args = fn["arguments"]
                probe(
                    fn,
                    "arguments",
                    {
                        **args,
                        "_coco_probe": "different"
                        if args.get("_coco_probe") != "different"
                        else "changed",
                    },
                )


def create_tokenizer(config: Mapping[str, Any]):
    backend = str(config.get("backend", "simple"))
    if backend == "simple":
        return SimpleTokenizer()
    if backend == "huggingface":
        model = config.get("model")
        model_path = config.get("model_path")
        if model and model_path:
            raise ValueError("set only one of tokenization.model or tokenization.model_path")
        if not model and not model_path:
            raise ValueError(
                "tokenization.model or tokenization.model_path is required for huggingface backend"
            )
        source = str(config.get("_resolved_model_path") or model_path or model)
        fingerprint_id = None
        if model_path:
            fingerprint_id = f"local:{Path(str(model_path)).name}"
        return HuggingFaceTokenizer(
            source,
            config.get("revision"),
            fingerprint_id=fingerprint_id,
            template_path=Path(config["template_path"]) if config.get("template_path") else None,
            trust_remote_code=bool(config.get("trust_remote_code", False)),
            local_files_only=bool(config.get("local_files_only", bool(model_path))),
        )
    raise ValueError(f"unsupported tokenizer backend: {backend}")

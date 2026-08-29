from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from hashlib import sha256
from typing import Any


class SimpleTokenizer:
    """Deterministic development tokenizer; never represents a deployed model."""

    _pattern = re.compile(r"\w+|[^\w\s]", re.UNICODE)

    @property
    def fingerprint(self) -> str:
        return "simple-regex:v1"

    @property
    def production_grade(self) -> bool:
        return False

    def count_request(
        self,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]],
    ) -> int:
        rendered = json.dumps(
            {"messages": messages, "tools": tools},
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        return len(self._pattern.findall(rendered))


class HuggingFaceTokenizer:
    def __init__(self, model: str, revision: str | None = None) -> None:
        try:
            from transformers import AutoTokenizer
        except ImportError as error:
            raise RuntimeError(
                "Hugging Face tokenization requires: pip install 'coco-benchmark[tokenizers]'"
            ) from error
        self._model = model
        self._revision = revision
        self._tokenizer = AutoTokenizer.from_pretrained(model, revision=revision)
        template = self._tokenizer.chat_template or ""
        digest = sha256(template.encode("utf-8")).hexdigest()[:16]
        self._fingerprint = f"huggingface:{model}:{revision or 'default'}:{digest}"

    @property
    def fingerprint(self) -> str:
        return self._fingerprint

    @property
    def production_grade(self) -> bool:
        return True

    def count_request(
        self,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]],
    ) -> int:
        kwargs: dict[str, Any] = {
            "tokenize": True,
            "add_generation_prompt": True,
        }
        if tools:
            kwargs["tools"] = list(tools)
        token_ids = self._tokenizer.apply_chat_template(list(messages), **kwargs)
        return len(token_ids)


def create_tokenizer(config: Mapping[str, Any]):
    backend = str(config.get("backend", "simple"))
    if backend == "simple":
        return SimpleTokenizer()
    if backend == "huggingface":
        model = config.get("model")
        if not model:
            raise ValueError("tokenization.model is required for huggingface backend")
        return HuggingFaceTokenizer(str(model), config.get("revision"))
    raise ValueError(f"unsupported tokenizer backend: {backend}")

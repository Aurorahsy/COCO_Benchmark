from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from hashlib import sha256
from pathlib import Path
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

    def _lexemes(self, messages, tools) -> list[str]:
        rendered = json.dumps(
            {"messages": messages, "tools": tools},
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
    ) -> None:
        try:
            from transformers import AutoTokenizer
        except ImportError as error:
            raise RuntimeError(
                "Hugging Face tokenization requires: pip install 'coco-benchmark[tokenizers]'"
            ) from error
        self._model = model
        self._revision = revision
        self._tokenizer = AutoTokenizer.from_pretrained(
            model,
            revision=revision,
            trust_remote_code=trust_remote_code,
            local_files_only=local_files_only,
        )
        template = self._tokenizer.chat_template or ""
        vocab = self._tokenizer.get_vocab() if hasattr(self._tokenizer, "get_vocab") else {}
        identity_bytes = json.dumps([template, vocab], sort_keys=True).encode("utf-8")
        digest = sha256(identity_bytes).hexdigest()[:16]
        identity = fingerprint_id or model
        self._fingerprint = f"huggingface:{identity}:{revision or 'default'}:{digest}"

    @property
    def fingerprint(self) -> str:
        return self._fingerprint

    @property
    def production_grade(self) -> bool:
        return True

    def count_request(self, messages, tools) -> int:
        return len(self.token_ids(messages, tools))

    def token_ids(
        self,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]],
    ) -> list[int]:
        kwargs: dict[str, Any] = {
            "tokenize": True,
            "add_generation_prompt": True,
        }
        if tools:
            kwargs["tools"] = list(tools)
        token_ids = self._tokenizer.apply_chat_template(list(messages), **kwargs)
        if isinstance(token_ids, Mapping):
            token_ids = token_ids["input_ids"]
        return list(token_ids)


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
            trust_remote_code=bool(config.get("trust_remote_code", False)),
            local_files_only=bool(config.get("local_files_only", bool(model_path))),
        )
    raise ValueError(f"unsupported tokenizer backend: {backend}")

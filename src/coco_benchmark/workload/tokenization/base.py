from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Protocol


class RequestTokenizer(Protocol):
    @property
    def fingerprint(self) -> str: ...

    @property
    def production_grade(self) -> bool: ...

    def count_request(
        self,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]],
    ) -> int: ...

    def token_ids(
        self,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]],
    ) -> list[int]: ...

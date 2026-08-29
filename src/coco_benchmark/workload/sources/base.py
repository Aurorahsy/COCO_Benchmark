from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any, Protocol


@dataclass(frozen=True, slots=True)
class SourceMetadata:
    source_type: str
    source_id: str
    license: str | None = None
    time_range: tuple[str, str] | None = None


class WorkloadSource(Protocol):
    def metadata(self) -> SourceMetadata: ...
    def iter_records(self) -> Iterator[Mapping[str, Any]]: ...

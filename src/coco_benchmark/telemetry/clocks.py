import time
from datetime import UTC, datetime
from typing import Protocol


class Clock(Protocol):
    def monotonic_ns(self) -> int: ...
    def wall_time(self) -> str: ...


class SystemClock:
    def monotonic_ns(self) -> int:
        return time.perf_counter_ns()

    def wall_time(self) -> str:
        return datetime.now(UTC).isoformat()

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class TimeoutConfig:
    connect_ms: int
    first_token_ms: int
    inter_event_stall_ms: int
    overall_ms: int

    def __post_init__(self) -> None:
        values = (self.connect_ms, self.first_token_ms, self.inter_event_stall_ms, self.overall_ms)
        if any(value <= 0 for value in values):
            raise ValueError("all timeouts must be positive")


@dataclass(frozen=True, slots=True)
class ReplayConfig:
    mode: str
    affinity_policy: str
    seed: int
    warmup_seconds: int
    measurement_seconds: int
    max_in_flight: int
    max_dispatch_lag_ms: int
    timeouts: TimeoutConfig

    def __post_init__(self) -> None:
        if self.measurement_seconds <= 0 or self.max_in_flight <= 0:
            raise ValueError("measurement_seconds and max_in_flight must be positive")


@dataclass(frozen=True, slots=True)
class StallSlo:
    request_itl_p99_ms: float
    maximum_stall_rate: float

    def __post_init__(self) -> None:
        if self.request_itl_p99_ms <= 0:
            raise ValueError("request_itl_p99_ms must be positive")
        if not 0 <= self.maximum_stall_rate <= 1:
            raise ValueError("maximum_stall_rate must be in [0, 1]")


@dataclass(frozen=True, slots=True)
class EvaluationConfig:
    stall_threshold_ms: float
    ttft_slo_ms: float
    e2e_slo_ms: float
    stall_slo: StallSlo
    stratify_by: tuple[str, ...]

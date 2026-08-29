from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class CorrelationKeys:
    run_id: str
    request_id: str
    attempt_id: str
    instance_id: str | None = None

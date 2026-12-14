from __future__ import annotations

from dataclasses import dataclass, field, replace

from coco_benchmark.domain.request import CanonicalRequest, RequestProfile


@dataclass(frozen=True, slots=True)
class RuntimeTarget:
    """Deployment-specific values applied to model-independent workload records."""

    endpoint: str
    model: str
    request_profile: RequestProfile = field(default_factory=RequestProfile)

    def __post_init__(self) -> None:
        if not self.endpoint.strip():
            raise ValueError("target endpoint is required")
        if not self.model.strip():
            raise ValueError("target model is required")


def assemble_request(
    template: CanonicalRequest, target: RuntimeTarget, *, cap: int | None = None
) -> CanonicalRequest:
    """Materialize a wire-ready request without mutating its workload template."""

    sampling = target.request_profile.sampling
    if cap is not None:
        sampling = replace(sampling, max_output_tokens=cap)
    values = {
        "model_ref": target.model,
        "sampling": sampling,
        "stream": target.request_profile.stream,
        "include_usage": target.request_profile.include_usage,
        "stop": target.request_profile.stop,
    }
    if target.request_profile.tool_choice is not None:
        values["tool_choice"] = target.request_profile.tool_choice
    return replace(template, **values)


@dataclass(frozen=True, slots=True)
class ReplayLimits:
    max_in_flight: int
    candidates: int
    prepared_bytes: int
    in_flight_bytes: int

    def __post_init__(self) -> None:
        if min(self.max_in_flight, self.prepared_bytes, self.in_flight_bytes) <= 0:
            raise ValueError("concurrency and byte limits must be positive")
        if self.candidates < 0:
            raise ValueError("candidates must be non-negative")

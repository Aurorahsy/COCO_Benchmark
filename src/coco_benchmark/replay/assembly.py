from __future__ import annotations

from dataclasses import dataclass, replace

from coco_benchmark.domain.request import CanonicalRequest


@dataclass(frozen=True, slots=True)
class RuntimeTarget:
    """Deployment-specific values applied to model-independent workload records."""

    endpoint: str
    model: str

    def __post_init__(self) -> None:
        if not self.endpoint.strip():
            raise ValueError("target endpoint is required")
        if not self.model.strip():
            raise ValueError("target model is required")


def assemble_request(template: CanonicalRequest, target: RuntimeTarget) -> CanonicalRequest:
    """Materialize a wire-ready request without mutating its workload template."""

    return replace(template, model_ref=target.model)

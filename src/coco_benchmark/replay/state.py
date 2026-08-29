from __future__ import annotations

from dataclasses import dataclass, field

from coco_benchmark.domain.run import RunStatus

_ALLOWED = {
    RunStatus.CREATED: {RunStatus.RUNNING, RunStatus.FAILED},
    RunStatus.RUNNING: {RunStatus.COMPLETED, RunStatus.DEGRADED, RunStatus.FAILED},
}


@dataclass(slots=True)
class RunLifecycle:
    status: RunStatus = RunStatus.CREATED
    history: list[str] = field(default_factory=lambda: [RunStatus.CREATED.value])

    def transition(self, target: RunStatus) -> None:
        if target not in _ALLOWED.get(self.status, set()):
            raise ValueError(f"invalid run transition: {self.status.value} -> {target.value}")
        self.status = target
        self.history.append(target.value)

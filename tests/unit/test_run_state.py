import pytest

from coco_benchmark.domain.run import RunStatus
from coco_benchmark.replay.state import RunLifecycle


def test_run_lifecycle_rejects_invalid_transition() -> None:
    lifecycle = RunLifecycle()
    lifecycle.transition(RunStatus.RUNNING)
    lifecycle.transition(RunStatus.COMPLETED)
    with pytest.raises(ValueError, match="invalid run transition"):
        lifecycle.transition(RunStatus.RUNNING)

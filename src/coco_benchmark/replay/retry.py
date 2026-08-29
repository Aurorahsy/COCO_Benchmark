from dataclasses import dataclass

from coco_benchmark.domain.response import ErrorCategory


@dataclass(frozen=True, slots=True)
class RetryPolicy:
    max_attempts: int = 1
    retryable_errors: frozenset[ErrorCategory] = frozenset()
    allow_cross_replica: bool = False

    def __post_init__(self) -> None:
        if self.max_attempts <= 0:
            raise ValueError("max_attempts must be positive")

    def should_retry(self, attempt_number: int, error: ErrorCategory) -> bool:
        return attempt_number < self.max_attempts and error in self.retryable_errors

"""Cache evidence and latency are independent gates. No averaging over waves."""

import random
from dataclasses import dataclass
from fractions import Fraction

from .sla import SlaThresholds, request_decision
from .throughput import in_flight
from .window import Observation


@dataclass(frozen=True)
class SteadyPlan:
    concurrency: int = 2
    rounds: int | None = None
    input_tokens: int = 512
    max_output_tokens: int = 32
    ratio: float = 0.75
    tolerance: float = 0.02

    total_requests: int | None = None
    force_max: bool = False
    schedule: str = "continuous"
    requests_per_second: float | None = None
    seed: int = 42

    def __post_init__(self):
        if self.schedule not in ("continuous", "waves", "steady", "poisson"):
            raise ValueError("请选择持续并发、同步轮次、等间隔或泊松到达")
        if type(self.seed) is not int or not 0 <= self.seed <= 2**32 - 1:
            raise ValueError("seed must be an integer in [0, 4294967295]")
        rate = self.requests_per_second
        if self.paced:
            if type(rate) not in (float, int) or not 0.000001 <= rate <= 1e9:
                raise ValueError("按速率到达需要 0.000001 到 10⁹ 之间的 requests_per_second")
        elif rate is not None:
            raise ValueError("只有等间隔或泊松到达模式可设置 requests_per_second")
        if type(self.force_max) is not bool:
            raise ValueError("force_max must be boolean")
        if type(self.concurrency) is not int or self.concurrency < 1:
            raise ValueError("concurrency must be a positive integer")
        if self.total_requests is not None:
            if type(self.total_requests) is not int or self.total_requests <= self.concurrency:
                raise ValueError("总条数须大于并发数，至少保留一条测量请求。")
            rounds = (self.total_requests - 1) // self.concurrency
            if self.rounds is not None and (type(self.rounds) is not int or self.rounds != rounds):
                raise ValueError("total_requests conflicts with rounds")
            object.__setattr__(self, "rounds", rounds)
        elif self.rounds is None:
            object.__setattr__(self, "rounds", 3)
        for name, limit in (
            ("concurrency", 128),
            ("rounds", 999),
            ("input_tokens", 131072),
            ("max_output_tokens", 131072),
        ):
            value = getattr(self, name)
            if type(value) is not int or not 1 <= value <= limit:
                raise ValueError(f"{name} must be an integer in [1, {limit}]")
        if self.total * self.input_tokens > 16_777_216 or self.total > 20000:
            raise ValueError("plan exceeds 16M input tokens or 20000 requests")
        for name in ("ratio", "tolerance"):
            x = getattr(self, name)
            if type(x) not in (float, int) or not 0 <= x < 1:
                raise ValueError(f"{name} must be in [0, 1)")
        if not 0 < self.shared < self.input_tokens:
            raise ValueError("ratio must leave a shared prefix and a private suffix")
        if not self.matches(self.shared, self.input_tokens):
            raise ValueError("target ratio is unreachable at this length and tolerance")

    @property
    def paced(self):
        return self.schedule in ("steady", "poisson")

    def arrivals_ms(self):
        """Seeded absolute offsets avoid drift when a slot is occupied."""
        if not self.paced:
            return None
        rng = random.Random(self.seed)
        offsets = [0]
        elapsed = 0.0
        for i in range(1, self.total):
            if self.schedule == "poisson":
                elapsed += rng.expovariate(self.requests_per_second)
            else:
                elapsed = i / self.requests_per_second
            offsets.append(round(elapsed * 1000))
        return offsets

    @property
    def shared(self):
        return round(self.input_tokens * Fraction(str(self.ratio)))

    @property
    def total(self):
        return self.total_requests or self.concurrency * (1 + self.rounds)

    def request_id(self, index):
        group, lane = divmod(index, self.concurrency)
        return f"w{group:03d}-lane{lane:03d}"

    def wave_size(self, index):
        return min(self.concurrency, self.total - index * self.concurrency)

    def matches(self, cached, total):
        return abs(Fraction(cached, total) - Fraction(str(self.ratio))) <= Fraction(
            str(self.tolerance)
        )


def cache_decision(item, plan):
    if not item.success:
        return "fail"
    n, c = item.input_tokens, item.cached_input_tokens
    if type(n) is not int or type(c) is not int or not 0 <= c <= n or not n:
        return "unknown"
    return "pass" if plan.matches(c, n) else "fail"


def _all(states):
    return "fail" if "fail" in states else "unknown" if "unknown" in states else "pass"


def evaluate_waves(
    rows: list[Observation], plan: SteadyPlan, slo: SlaThresholds, *, partial=False
) -> dict:
    by_id = {r.summary.request_id: r for r in rows}
    if (
        len(by_id) != len(rows)
        or (not partial and len(rows) != plan.total)
        or not by_id.keys() <= {plan.request_id(i) for i in range(plan.total)}
    ):
        raise ValueError("incomplete steady waves")
    waves = []
    previous = 0
    if rows and plan.schedule != "waves":
        spans = [(r.started, r.terminal) for r in rows]
        duration = max(r.terminal for r in rows) - min(r.started for r in rows)
        rates = in_flight(spans, max(1, duration), percentiles=False)
        if rates["peak_in_flight"] > plan.concurrency:
            raise ValueError("steady concurrency exceeded")
        offsets = plan.arrivals_ms()
        if offsets is not None:
            base = None
            for index, offset in enumerate(offsets):
                row = by_id.get(plan.request_id(index))
                if row is None:
                    continue
                if base is None:
                    base = row.planned - offset * 1_000_000
                if row.planned != base + offset * 1_000_000:
                    raise ValueError("inconsistent arrival schedule")
    warmed = None
    ratios = []
    for i in range(plan.rounds + 1):
        start = i * plan.concurrency
        cohort = [
            row
            for index in range(start, start + plan.wave_size(i))
            if (row := by_id.get(plan.request_id(index))) is not None
        ]
        if not cohort:
            continue
        if min(r.started for r in cohort) < previous:
            raise ValueError("request started before its warmup or wave barrier")
        if plan.schedule == "waves":
            previous = max(r.terminal for r in cohort)
        elif i == 0:
            # All workers draw distinct branches from the same warmed prefix.
            previous = min(r.terminal for r in cohort)
        if i == 0:
            warmed = all(r.summary.success for r in cohort)
            if warmed and len(cohort) < plan.concurrency:
                warmed = None
            continue
        cache = [cache_decision(r.summary, plan) for r in cohort]
        latency = [request_decision(r.summary, slo) for r in cohort]
        measured = [
            r.summary.cached_input_tokens / r.summary.input_tokens
            for r, c in zip(cohort, cache)
            if r.summary.success and c != "unknown"
        ]
        ratios.extend(measured)
        waves.append(
            {
                "wave": i,
                **({"size": len(cohort)} if partial or plan.total_requests is not None else {}),
                "cache": _all(cache),
                "sla": _all(["fail" if v == "error" else v for v in latency]),
                "hits": cache.count("pass"),
                "unknown": cache.count("unknown"),
                "low": min(measured, default=None),
                "high": max(measured, default=None),
                "skew_ms": (max(r.started for r in cohort) - min(r.started for r in cohort)) / 1e6,
            }
        )
    cache = _all([w["cache"] for w in waves]) if waves else "unknown"
    latency = _all([w["sla"] for w in waves]) if waves else "unknown"
    output = {}
    if plan.force_max:
        missing = sum(r.summary.output_tokens is None for r in rows)
        mismatch = sum(r.summary.output_tokens not in (None, plan.max_output_tokens) for r in rows)
        output = {
            "forced_output": "fail" if mismatch else "unknown" if missing or not rows else "pass",
            "output_mismatch": mismatch,
            "output_unknown": missing,
        }
    return {
        **output,
        "warmup_ok": warmed,
        "cache": cache,
        "sla": latency,
        "decision": _all(
            [
                cache,
                latency,
                output.get("forced_output", "pass"),
                "fail" if warmed is False else "pass",
                "unknown" if partial else "pass",
            ]
        ),
        "observed": len(ratios),
        "low": min(ratios, default=None),
        "high": max(ratios, default=None),
        "waves": waves,
    }

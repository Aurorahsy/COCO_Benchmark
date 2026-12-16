"""Small thread-safe aggregates. No network, raw messages or UI I/O in the consumer."""

from __future__ import annotations

import asyncio
import sys
from collections import Counter
from dataclasses import asdict
from threading import Lock
from time import perf_counter_ns

from coco_benchmark.domain.response import ResponseEventType as Event

from .sla import SlaThresholds, request_decision


class LiveMetrics:
    def __init__(self, plan):
        self.adjustable = False
        self.target = plan.concurrency
        self.max_target = plan.total
        self.min_target = 1
        self.limits = {}
        self.changes = []
        self.measured = []
        self.sla_counts = Counter()
        self.thresholds = SlaThresholds()
        self.trial = 1
        self.trials = []
        self.plan = plan
        self.lock = Lock()
        self.stop_ns = self.early_stop = None
        self.origin = self.end = None
        self.active = {}
        self.peak = self.wave = self.done = self.failed = self.warmup_done = 0
        self.ttft_sum = self.tpot_sum = self.output = 0
        self.firsts = self.decodes = self.usage = 0

    def next_trial(self, plan, rows):
        fresh = LiveMetrics(plan)
        with self.lock:
            for name, value in vars(fresh).items():
                if name not in ("lock", "stop_ns"):
                    setattr(self, name, value)
            self.trial = len(rows) + 1
            self.trials = list(rows)

    def activate(self, sla, ceiling, minimum=1):
        with self.lock:
            self.thresholds = sla
            self.limits = asdict(sla)
            self.max_target = ceiling
            self.min_target = minimum
            self.adjustable = True

    def adjust(self, payload):
        from coco_benchmark.config.controls import thresholds

        with self.lock:
            if not self.adjustable or self.stopping() or self.done == self.plan.total:
                raise ValueError("本轮已结束或暂时无法调整")
            if (
                type(payload.get("trial")) is not int
                or type(payload.get("revision")) is not int
                or payload["trial"] != self.trial
                or payload["revision"] != len(self.changes)
            ):
                raise ValueError("轮次或参数已变化，请重新打开调整面板")
            target = payload.get("concurrency", self.target)
            if type(target) is not int or not self.min_target <= target <= self.max_target:
                raise ValueError(f"当前允许并发 {self.min_target}–{self.max_target}")
            if target != self.target and self.done + len(self.active) >= self.plan.total:
                raise ValueError("请求已全部发出，只能调整 SLA")
            patch = payload.get("sla", {})
            if not isinstance(patch, dict):
                raise TypeError("sla 须为字段表")
            limits = asdict(thresholds({**self.limits, **patch}))
            if target != self.target or limits != self.limits:
                self.changes.append(
                    {
                        "at_ns": perf_counter_ns(),
                        "completed": self.done,
                        "previous_concurrency": self.target,
                        "concurrency": target,
                        "previous_sla": self.limits,
                        "sla": limits,
                    }
                )
                if limits != self.limits:
                    self.thresholds = SlaThresholds(**limits)
                    self.sla_counts = Counter(
                        request_decision(item, self.thresholds) for item in self.measured
                    )
                self.target, self.limits = target, limits
            return {
                "revision": len(self.changes),
                "trial": self.trial,
                "concurrency": self.target,
                "sla": self.limits,
            }

    def freeze(self):
        with self.lock:
            self.adjustable = False
            return list(self.changes)

    def request_stop(self):
        # Also called from the CLI signal handler. Never wait on the consumer lock.
        if self.stop_ns is None:
            self.stop_ns = perf_counter_ns()

    def stopping(self):
        return self.stop_ns is not None

    def finish_partial(self, info, start_ns, summaries):
        with self.lock:
            self.early_stop = info
            self.origin, self.end = start_ns, info["end_ns"]
            self.active.clear()
            # First output may already have arrived on a cancelled stream.
            firsts = [x.ttft_ms for x in summaries if x.ttft_ms is not None]
            self.firsts, self.ttft_sum = len(firsts), sum(firsts)

    def observe(self, event, index, summary=None):
        kind = event.event_type
        if (
            kind
            not in (
                Event.ATTEMPT_STARTED,
                Event.CHUNK_RECEIVED,
                Event.TEXT_DELTA,
                Event.TOOL_CALL_DELTA,
                Event.REASONING_DELTA,
                Event.TOKEN_EMITTED,
            )
            and summary is None
        ):
            return
        now = event.client_monotonic_ns
        with self.lock:
            if kind == Event.ATTEMPT_STARTED:
                self.origin = now if self.origin is None else min(now, self.origin)
                self.active[index] = (now, None)
                self.wave = max(self.wave, self.plan.group(index))
                self.peak = max(self.peak, len(self.active))
            elif summary is not None:
                self.active.pop(index, None)
                self.done += 1
                self.warmup_done += index < self.plan.warmup
                if index >= self.plan.warmup:
                    self.measured.append(summary)
                    self.sla_counts[request_decision(summary, self.thresholds)] += 1
                self.end = max(self.end or 0, now)
                if not summary.success:
                    self.failed += 1
                else:
                    if summary.output_tokens is not None:
                        self.output += summary.output_tokens
                        self.usage += 1
                    if summary.tpot_ms is not None:
                        self.decodes += 1
                        self.tpot_sum += summary.tpot_ms
            elif self.active.get(index) is not None:
                start, chunk = self.active[index]
                if kind == Event.CHUNK_RECEIVED:
                    self.active[index] = (start, now)
                else:
                    self.ttft_sum += ((chunk or now) - start) / 1e6
                    self.firsts += 1
                    self.active[index] = None

    def snapshot(self):
        with self.lock:
            end = self.end if self.early_stop or self.done == self.plan.total else perf_counter_ns()
            elapsed = max(0, end - self.origin) / 1e9 if self.origin is not None else 0
            return {
                "trial": self.trial,
                "trials": self.trials,
                "client_checks": {
                    "passed": self.sla_counts["pass"],
                    "failed": self.sla_counts["fail"] + self.sla_counts["error"],
                    "unknown": self.sla_counts["unknown"],
                    "measured": len(self.measured),
                },
                "total": self.plan.total,
                "done": self.done,
                "failed": self.failed,
                "schedule": self.plan.schedule,
                "requests_per_second": self.plan.requests_per_second,
                "stopping": self.stopping(),
                "early_stop": self.early_stop,
                "started": self.early_stop["started"]
                if self.early_stop
                else self.done + len(self.active),
                "warmup_done": self.warmup_done,
                "warmup": self.plan.warmup,
                "wave": self.wave,
                "rounds": self.plan.rounds,
                "elapsed": elapsed,
                "active": len(self.active),
                "peak": self.peak,
                "concurrency": self.target,
                "adjustable": self.adjustable,
                "min_target": self.min_target,
                "max_target": self.max_target,
                "revision": len(self.changes),
                "sla": self.limits,
                "ttft_ms": self.ttft_sum / self.firsts if self.firsts else None,
                "tpot_ms": self.tpot_sum / self.decodes if self.decodes else None,
                "output_tps": self.output / elapsed if elapsed and self.usage else None,
                "completed_qps": self.done / elapsed if elapsed else None,
                "firsts": self.firsts,
                "decodes": self.decodes,
                "usage": self.usage,
            }

    def print_progress(self):
        s = self.snapshot()
        phase = f"测量 {s['wave']}/{s['rounds']}" if s["wave"] else "预热"

        if self.plan.schedule != "waves":
            name = {"continuous": "持续并发", "steady": "等间隔", "poisson": "泊松"}[
                self.plan.schedule
            ]
            phase = f"{name} 已发 {s['started']} 预热完成 {s['warmup_done']}/{s['warmup']}"
            if s["started"] == s["total"] and s["active"]:
                phase += " 排空中"

        if s["stopping"] and s["done"] < s["total"]:
            phase = "已提前终止" if s["early_stop"] else "正在终止并生成报告"

        def metric(k):
            return "—" if s[k] is None else f"{s[k]:.2f}"

        checks = s["client_checks"]
        phase += (
            f" 客户端单请求 SLA {checks['passed']}/{checks['measured']} "
            f"未达标 {checks['failed']} 未知 {checks['unknown']}"
        )
        print(
            f"[第 {s['trial']} 次 · {phase}] 完成 {s['done']}/{s['total']} 失败 {s['failed']} "
            f"在途 {s['active']}/{s['concurrency']} TTFT {metric('ttft_ms')} ms "
            f"TPOT {metric('tpot_ms')} ms 输出 TPS {metric('output_tps')} "
            f"耗时 {s['elapsed']:.1f}s",
            file=sys.stderr,
            flush=True,
        )

    async def watch(self):
        while True:
            self.print_progress()
            await asyncio.sleep(1)

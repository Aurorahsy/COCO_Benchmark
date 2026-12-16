"""Read only the growing logs of a steady run owned by another local process."""

import json
import re
from math import isfinite
from time import perf_counter_ns, time
from uuid import UUID

from .report import check_files


def _number(value):
    if type(value) not in (float, int) or not isfinite(value) or value < 0:
        raise ValueError("invalid metric")
    return value


class FollowRun:
    def __init__(self, root, run_id):
        self.path = root / str(UUID(run_id))
        check_files(self.path)
        self.events = self.path / "events.jsonl"
        self.requests = self.path / "requests.jsonl"
        if not self.events.is_file() or not self.requests.is_file():
            raise ValueError("未找到该运行的事件和请求文件")
        self.offsets = {self.events: 0, self.requests: 0}
        self.active = set()
        self.peak = self.wave = self.done = self.failed = 0
        self.cancelled = self.summaries = 0
        self.start = self.end = None
        self.sums = {"ttft_ms": 0, "tpot_ms": 0, "output_tokens": 0}
        self.counts = dict.fromkeys(self.sums, 0)

    def _read(self, path):
        # Ignore a partial last line. Limit catch-up work on each status request.
        with path.open("rb") as f:
            f.seek(self.offsets[path])
            stop = f.tell() + 64 * 1024**2
            while f.tell() < stop:
                line = f.readline(1024**2)
                if not line.endswith(b"\n"):
                    if len(line) == 1024**2:
                        raise ValueError("oversized record")
                    break
                if path == self.requests:
                    self._request(json.loads(line))
                elif (
                    b'"attempt_started"' in line
                    or b'"stream_closed"' in line
                    or b'"attempt_error"' in line
                    or b'"attempt_cancelled"' in line
                ):
                    self._event(json.loads(line))
                self.offsets[path] += len(line)
            return f.tell() >= stop

    def _event(self, row):
        match = re.fullmatch(r"w(\d{3,})-lane\d{3,}", row["request_id"])
        if not match or row["run_id"] != self.path.name:
            raise ValueError("expected local steady run")
        if row["event_type"] == "attempt_started":
            stamp = _number(row["client_monotonic_ns"])
            self.start = min(self.start or stamp, stamp)
            self.active.add(row["request_id"])
            self.wave = max(self.wave, int(match[1]))
            self.peak = max(self.peak, len(self.active))
        elif row["event_type"] in ("stream_closed", "attempt_error", "attempt_cancelled"):
            self.active.discard(row["request_id"])
            if row["event_type"] == "attempt_cancelled":
                self.cancelled += 1
                self.end = max(self.end or 0, _number(row["client_monotonic_ns"]))
                return
            self.done += 1
            self.failed += row["event_type"] != "stream_closed"

    def _request(self, row):
        self.end = max(self.end or 0, _number(row["terminal_ns"]))
        self.summaries += 1
        for key in self.sums:
            if row.get(key) is not None and (row["success"] or key == "ttft_ms"):
                self.sums[key] += _number(row[key])
                self.counts[key] += 1

    def status(self, paths):
        check_files(self.path)
        complete = (self.path / "receipt.json").is_file() and (
            self.path / "receipt.sha256"
        ).is_file()
        catching_up = self._read(self.events) or self._read(self.requests)
        complete = complete and not catching_up
        if complete and self.path not in paths:
            paths.append(self.path)
        end = self.end if complete else perf_counter_ns()
        seconds = max(0, end - self.start) / 1e9 if self.start and end else 0
        message = (
            "只读跟踪其他进程，指标来自已落盘记录。总量以最终报告为准，TTFT 仅统计已结束请求。"
        )
        if self.cancelled:
            message += f" 已取消 {self.cancelled} 条，不计入失败。"
        if self.summaries != self.done:
            message += f" 已落盘 {self.summaries} 条请求摘要，部分用量尚在写入。"
        if catching_up:
            message = "正在读取已有事件，请稍候…"
        elif not complete and time() - self.events.stat().st_mtime > 120:
            message = "超过 120 秒没有新事件，请检查原进程。当前数值为最后记录。"
        return {
            "external": True,
            "state": "finished" if complete else "running",
            "index": paths.index(self.path) if complete else None,
            "job_id": self.path.name,
            "message": message,
            "wave": self.wave,
            "active": len(self.active) if not catching_up else None,
            "catching_up": catching_up,
            "peak": self.peak,
            "elapsed": seconds,
            "done": self.done,
            "failed": self.failed,
            "firsts": self.counts["ttft_ms"],
            "decodes": self.counts["tpot_ms"],
            "usage": self.counts["output_tokens"],
            "ttft_ms": self.sums["ttft_ms"] / self.counts["ttft_ms"]
            if self.counts["ttft_ms"]
            else None,
            "tpot_ms": self.sums["tpot_ms"] / self.counts["tpot_ms"]
            if self.counts["tpot_ms"]
            else None,
            "output_tps": self.sums["output_tokens"] / seconds
            if seconds and self.counts["output_tokens"]
            else None,
            "completed_qps": self.done / seconds if seconds else None,
        }

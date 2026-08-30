from __future__ import annotations

from collections.abc import Iterable
from typing import Any


def _value(value: Any, suffix: str = "") -> str:
    if value is None:
        return "N/A"
    if isinstance(value, float):
        return f"{value:.2f}{suffix}"
    return f"{value}{suffix}"


def render_table(title: str, rows: Iterable[tuple[str, str]]) -> str:
    materialized = [
        (label, value if len(value) <= 72 else f"...{value[-69:]}") for label, value in rows
    ]
    label_width = max(20, *(len(label) + 2 for label, _ in materialized))
    value_width = max(
        20,
        *(len(value) + 2 for _, value in materialized),
        len(title) - label_width + 1,
    )
    top = f"+{'-' * label_width}+{'-' * value_width}+"
    header = f"| {title:<{label_width + value_width - 1}} |"
    middle = top
    body = [
        f"| {label:<{label_width - 2}} | {value:<{value_width - 2}} |"
        for label, value in materialized
    ]
    bottom = middle
    return "\n".join([top, header, middle, *body, bottom])


def render_run_summary(receipt: dict[str, Any], output_directory: str) -> str:
    counts = receipt["request_counts"]
    sla = receipt["sla"]
    stability = receipt["stability"]
    client = receipt["client_self_check"]
    rows = [
        ("Run ID", str(receipt["run_id"])),
        ("Status", str(receipt["status"])),
        ("Requests", f"{counts['successful']}/{counts['total']} successful"),
        ("Duration", _value(receipt["time_window"]["duration_ms"], " ms")),
        ("TTFT p50 / p99", f"{_value(sla['ttft_p50_ms'])} / {_value(sla['ttft_p99_ms'])} ms"),
        (
            "TPOT p50 / p95 / p99",
            f"{_value(sla['tpot_p50_ms'])} / {_value(sla['tpot_p95_ms'])} / {_value(sla['tpot_p99_ms'])} ms",
        ),
        ("E2E p50 / p99", f"{_value(sla['e2e_p50_ms'])} / {_value(sla['e2e_p99_ms'])} ms"),
        ("Output interval p99", _value(sla["inter_output_p99_ms"], " ms")),
        ("Goodput", f"{sla['goodput_requests']} ({sla['goodput_ratio'] * 100:.2f}%)"),
        ("Stable", str(stability["stable"])),
        ("Client healthy", str(client["healthy"])),
        ("Artifacts", output_directory),
    ]
    return render_table("COCO Benchmark Summary", rows)

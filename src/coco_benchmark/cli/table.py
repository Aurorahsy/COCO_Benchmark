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


def render_grid(title: str, headers: tuple[str, ...], rows: Iterable[tuple[str, ...]]) -> str:
    materialized = list(rows)
    widths = [
        max(len(headers[index]), *(len(row[index]) for row in materialized)) + 2
        for index in range(len(headers))
    ]
    border = "+" + "+".join("-" * width for width in widths) + "+"
    inner_width = sum(widths) + len(widths) - 1
    title_row = f"| {title:<{inner_width - 2}} |"

    def cells(values: tuple[str, ...]) -> str:
        return (
            "|"
            + "|".join(f" {value:<{widths[index] - 2}} " for index, value in enumerate(values))
            + "|"
        )

    return "\n".join(
        [
            border,
            title_row,
            border,
            cells(headers),
            border,
            *(cells(row) for row in materialized),
            border,
        ]
    )


def render_run_summary(receipt: dict[str, Any], output_directory: str) -> str:
    counts = receipt["request_counts"]
    sla = receipt["sla"]
    stability = receipt["stability"]
    client = receipt["client_self_check"]
    errors = ", ".join(f"{key}={value}" for key, value in sorted(receipt["error_counts"].items()))
    overview = [
        ("Run ID", str(receipt["run_id"])),
        ("Status", str(receipt["status"])),
        ("Model", str(receipt["input_contract"]["model"])),
        ("Endpoint", str(receipt["input_contract"]["endpoint"])),
        ("Requests", f"{counts['successful']}/{counts['total']} successful"),
        ("Duration", _value(receipt["time_window"]["duration_ms"], " ms")),
    ]
    latency_rows = [
        (
            "TTFT",
            _value(sla["ttft_p50_ms"]),
            _value(sla["ttft_p95_ms"]),
            _value(sla["ttft_p99_ms"]),
            _value(sla["thresholds"]["ttft_ms"]),
        ),
        (
            "TPOT",
            _value(sla["tpot_p50_ms"]),
            _value(sla["tpot_p95_ms"]),
            _value(sla["tpot_p99_ms"]),
            _value(sla["thresholds"]["tpot_ms"]),
        ),
        (
            "E2E",
            _value(sla["e2e_p50_ms"]),
            _value(sla["e2e_p95_ms"]),
            _value(sla["e2e_p99_ms"]),
            _value(sla["thresholds"]["e2e_ms"]),
        ),
        (
            "Output interval",
            _value(sla["inter_output_p50_ms"]),
            _value(sla["inter_output_p95_ms"]),
            _value(sla["inter_output_p99_ms"]),
            _value(sla["thresholds"]["inter_output_p99_ms"]),
        ),
    ]
    quality = [
        ("Success rate", f"{stability['success_rate'] * 100:.2f}%"),
        ("Goodput", f"{sla['goodput_requests']} ({sla['goodput_ratio'] * 100:.2f}%)"),
        ("Stable", str(stability["stable"])),
        ("E2E CV", _value(stability["e2e_cv"])),
        ("Client healthy", str(client["healthy"])),
        ("Max dispatch lag", _value(client["max_dispatch_lag_ms"], " ms")),
        ("Errors", errors or "None"),
    ]
    return "\n\n".join(
        [
            render_table("Run Overview", overview),
            render_grid("Latency & SLA (ms)", ("Metric", "p50", "p95", "p99", "SLO"), latency_rows),
            render_table("Quality & Stability", quality),
            render_table("Artifacts", [("Directory", output_directory)]),
        ]
    )

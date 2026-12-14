from __future__ import annotations

from collections.abc import Iterable
from typing import Any


def _value(value: Any, suffix: str = "") -> str:
    if value is None:
        return "N/A"
    if isinstance(value, float):
        return f"{value:.2f}{suffix}"
    return f"{value}{suffix}"


def _slo_result(observed: float | None, threshold: float) -> str:
    if observed is None:
        return "N/A"
    return "PASS" if observed <= threshold else "FAIL"


def _check_result(passed: bool) -> str:
    return "PASS" if passed else "FAIL"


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
        ("Duration", _value(receipt["time_window"]["duration_ms"], " ms")),
    ]
    total = counts["total"]
    request_rows = [
        ("Total", str(total), "100.00%" if total else "0.00%"),
        (
            "Successful",
            str(counts["successful"]),
            f"{counts['successful'] / total * 100:.2f}%" if total else "0.00%",
        ),
        (
            "Failed",
            str(counts["failed"]),
            f"{counts['failed'] / total * 100:.2f}%" if total else "0.00%",
        ),
        (
            "Goodput",
            str(sla["goodput_requests"]),
            f"{sla['goodput_ratio'] * 100:.2f}%",
        ),
    ]
    if "goodput_unknown" in sla:
        unknown = sla["goodput_unknown"]
        request_rows.append(
            ("SLA unknown", str(unknown), f"{unknown / total:.2%}" if total else "-")
        )
    metrics = [
        ("TTFT", "First output", "ttft", "ttft_ms"),
        ("TPOT", "Time per output token", "tpot", "tpot_ms"),
        ("E2E", "End to end", "e2e", "e2e_ms"),
    ]
    granularity = sla.get("output_granularity")
    for kind, label in (("token", "ITL"), ("chunk", "Chunk gap")):
        if granularity == kind or sla.get(f"{kind}_samples"):
            metrics.append((label, f"Request {label} p99", kind, "inter_output_p99_ms"))
    if granularity is None:
        metrics.append(("Gap", "Request gap p99", "inter_output", "inter_output_p99_ms"))
    latency_rows = []
    for label, meaning, key, limit in metrics:
        threshold = sla["thresholds"][limit]
        latency_rows.append(
            (
                label,
                meaning,
                _value(sla.get(f"{key}_samples")),
                *(_value(sla.get(f"{key}_p{q}_ms")) for q in (50, 90, 95, 99)),
                _value(threshold),
                _slo_result(sla.get(f"{key}_p99_ms"), threshold),
            )
        )
    rates = receipt.get("throughput")
    throughput = []
    if rates:
        throughput.append(
            render_table(
                "Trace throughput",
                [
                    (
                        "Completed QPS / QPM",
                        f"{_value(rates['completed_qps'])} / {_value(rates['completed_qpm'])}",
                    ),
                    ("Success QPS", _value(rates["successful_qps"])),
                    ("Goodput QPS", _value(rates["goodput_qps"])),
                    (
                        "Input TPS / TPM",
                        f"{_value(rates['input_tps'])} / {_value(rates['input_tpm'])}",
                    ),
                    (
                        "Output TPS / TPM",
                        f"{_value(rates['output_tps'])} / {_value(rates['output_tpm'])}",
                    ),
                    ("Decode TPS p50", _value(sla.get("decode_p50_tps"))),
                    (
                        "In flight avg / peak",
                        f"{_value(rates['mean_in_flight'])} / {_value(rates['peak_in_flight'])}",
                    ),
                ],
            )
        )
    check_rows = [
        (
            "Success rate",
            f"{stability['success_rate'] * 100:.2f}%",
            ">= 99.00%",
            _check_result(stability["success_rate"] >= 0.99),
        ),
        (
            "Sample size",
            str(stability["sample_size"]),
            ">= 30",
            _check_result(stability["sample_size"] >= 30),
        ),
        (
            "E2E CV",
            _value(stability["e2e_cv"]),
            "<= 0.50",
            _check_result(stability["e2e_cv"] <= 0.5),
        ),
        (
            "Max dispatch lag",
            _value(client["max_dispatch_lag_ms"], " ms"),
            f"<= {_value(client['threshold_ms'], ' ms')}",
            _check_result(client["healthy"]),
        ),
    ]
    window = receipt.get("measurement")
    if window:
        cohort = window["cohort"]
        measured = window["throughput"]
        outcomes = window["sla"]
        gates = [(name, value.upper()) for name, value in outcomes["window_checks"].items()]
        throughput.insert(
            0,
            render_table(
                "Measurement window",
                [
                    ("Window decision", window["decision"].upper()),
                    ("Duration", _value(window["duration_ms"], " ms")),
                    (
                        "Planned / started / completed",
                        f"{cohort['planned']} / {window['events']['started']} / {window['events']['completed']}",
                    ),
                    ("Completed QPS", _value(measured["completed_qps"])),
                    ("Goodput QPS", _value(measured["goodput_qps"])),
                    (
                        "Input / output TPS",
                        f"{_value(measured['input_tps'])} / {_value(measured['output_tps'])}",
                    ),
                    ("Mean in flight", _value(measured["mean_in_flight"])),
                    ("Cohort failed / unfinished", f"{cohort['failed']} / {cohort['unfinished']}"),
                    ("Cohort TTFT p90", _value(outcomes["ttft_p90_ms"], " ms")),
                    ("Cohort goodput ratio", _value(outcomes["goodput_ratio"])),
                    *gates,
                ],
            ),
        )
    details = [
        ("Overall stability", _check_result(stability["stable"])),
        ("Stability reasons", ", ".join(stability["reasons"]) or "None"),
        ("Dispatch violations", str(client["dispatch_lag_violations"])),
        ("Error categories", errors or "None"),
    ]
    if sla["thresholds"].get("min_decode_tps") is not None:
        details.append(("Min decode TPS", _value(sla["thresholds"]["min_decode_tps"])))
    for name, verdict in sla.get("window_checks", {}).items():
        actual = sla["goodput_ratio"] if name == "min_goodput_ratio" else sla[name]
        op = ">=" if name == "min_goodput_ratio" else "<="
        limit = sla["thresholds"][name]
        details.append((f"Run {name}", f"{_value(actual)} {op} {_value(limit)}: {verdict.upper()}"))
    for index, message in enumerate(receipt.get("metadata", {}).get("error_samples", []), 1):
        details.append((f"Error sample {index}", str(message)))
    return "\n\n".join(
        [
            render_table("Whole trace" if window else "Run Overview", overview),
            render_grid("Request Outcome", ("Outcome", "Count", "Share"), request_rows),
            *throughput,
            render_grid(
                "Whole trace latency & SLA (ms)" if window else "Latency & SLA (ms)",
                ("Metric", "Meaning", "N", "p50", "p90", "p95", "p99", "SLO", "p99 check"),
                latency_rows,
            ),
            render_grid(
                "Stability & Client Checks",
                ("Check", "Observed", "Requirement", "Result"),
                check_rows,
            ),
            render_table("Diagnostics", details),
            render_table("Artifacts", [("Directory", output_directory)]),
        ]
    )

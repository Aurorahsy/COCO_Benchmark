from coco_benchmark.cli.table import render_grid, render_run_summary, render_table


def test_table_borders_have_equal_width() -> None:
    rendered = render_table("Summary", [("Short", "1"), ("Long label", "some value")])
    widths = {len(line) for line in rendered.splitlines()}
    assert widths == {len(rendered.splitlines()[0])}


def test_grid_borders_have_equal_width() -> None:
    rendered = render_grid(
        "Latency & SLA (ms)",
        ("Metric", "p50", "p95", "p99", "SLO"),
        [("TTFT", "10.00", "15.00", "20.00", "2000.00")],
    )
    assert len({len(line) for line in rendered.splitlines()}) == 1


def test_run_summary_contains_tpot() -> None:
    receipt = {
        "run_id": "run-1",
        "status": "completed",
        "input_contract": {
            "model": "example-model",
            "endpoint": "http://127.0.0.1:8000",
        },
        "request_counts": {"total": 2, "successful": 2, "failed": 0},
        "time_window": {"duration_ms": 1000},
        "sla": {
            "thresholds": {
                "ttft_ms": 2000,
                "tpot_ms": 200,
                "e2e_ms": 30000,
                "inter_output_p99_ms": 200,
            },
            "ttft_p50_ms": 10,
            "ttft_p95_ms": 18,
            "ttft_p99_ms": 20,
            "tpot_p50_ms": 3,
            "tpot_p95_ms": 4,
            "tpot_p99_ms": 5,
            "e2e_p50_ms": 100,
            "e2e_p95_ms": 115,
            "e2e_p99_ms": 120,
            "inter_output_p50_ms": 3,
            "inter_output_p95_ms": 5,
            "inter_output_p99_ms": 6,
            "goodput_requests": 2,
            "goodput_ratio": 1.0,
        },
        "stability": {
            "stable": False,
            "success_rate": 1.0,
            "e2e_cv": 0.1,
            "sample_size": 2,
            "reasons": ["sample_size_below_30"],
        },
        "client_self_check": {
            "healthy": True,
            "max_dispatch_lag_ms": 2.5,
            "dispatch_lag_violations": 0,
            "threshold_ms": 100,
        },
        "error_counts": {},
        "metadata": {
            "error_samples": ["HTTP 400: unsupported tool schema"],
        },
    }
    rendered = render_run_summary(receipt, "/tmp/results")
    assert "Run Overview" in rendered
    assert "Request Outcome" in rendered
    assert "Latency & SLA (ms)" in rendered
    assert "Stability & Client Checks" in rendered
    assert "Diagnostics" in rendered
    assert "Artifacts" in rendered
    assert "TPOT" in rendered
    assert "Request gap p99" in rendered
    assert "ITL" not in rendered
    assert "sample_size_below_30" in rendered
    assert "PASS" in rendered
    assert "FAIL" in rendered
    assert "HTTP 400: unsupported tool schema" in rendered
    assert "None" in rendered
    for section in rendered.split("\n\n"):
        assert len({len(line) for line in section.splitlines()}) == 1

from coco_benchmark.cli.table import render_run_summary, render_table


def test_table_borders_have_equal_width() -> None:
    rendered = render_table("Summary", [("Short", "1"), ("Long label", "some value")])
    widths = {len(line) for line in rendered.splitlines()}
    assert widths == {len(rendered.splitlines()[0])}


def test_run_summary_contains_tpot() -> None:
    receipt = {
        "run_id": "run-1",
        "status": "completed",
        "request_counts": {"total": 2, "successful": 2, "failed": 0},
        "time_window": {"duration_ms": 1000},
        "sla": {
            "ttft_p50_ms": 10,
            "ttft_p99_ms": 20,
            "tpot_p50_ms": 3,
            "tpot_p95_ms": 4,
            "tpot_p99_ms": 5,
            "e2e_p50_ms": 100,
            "e2e_p99_ms": 120,
            "inter_output_p99_ms": 6,
            "goodput_requests": 2,
            "goodput_ratio": 1.0,
        },
        "stability": {"stable": True},
        "client_self_check": {"healthy": True},
    }
    rendered = render_run_summary(receipt, "/tmp/results")
    assert "TPOT p50 / p95 / p99" in rendered
    assert len({len(line) for line in rendered.splitlines()}) == 1

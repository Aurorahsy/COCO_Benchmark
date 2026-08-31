from coco_benchmark.cli.main import _ProgressPrinter


def test_progress_is_written_to_stderr(capsys) -> None:
    printer = _ProgressPrinter(minimum_interval=0)

    printer(1, 2, 1, 0)
    printer(2, 2, 1, 1)

    captured = capsys.readouterr()
    assert captured.out == ""
    assert "Progress 1/2" in captured.err
    assert "Progress 2/2" in captured.err
    assert "successful=1 failed=1" in captured.err

from pathlib import Path

from coco_benchmark.cli.main import _normalize_endpoint, build_parser


def test_run_cli_uses_server_and_protocol_positionals() -> None:
    args = build_parser().parse_args(
        [
            "run",
            "127.0.0.1:8000",
            "openai-chat",
            "--dataset",
            "datasets/example",
            "--dataset-id",
            "example-v1",
        ]
    )

    assert args.server == "127.0.0.1:8000"
    assert args.protocol == "openai-chat"
    assert args.dataset == Path("datasets/example")
    assert args.model is None


def test_build_cli_requires_protocol_and_dataset_id() -> None:
    args = build_parser().parse_args(
        [
            "build-dataset",
            "openai-chat",
            "--dataset-id",
            "example-v1",
            "--config",
            "dataset.yaml",
            "--output-dir",
            "dataset",
        ]
    )

    assert args.protocol == "openai-chat"
    assert args.dataset_id == "example-v1"


def test_endpoint_normalization() -> None:
    assert _normalize_endpoint("127.0.0.1:8000") == "http://127.0.0.1:8000"
    assert _normalize_endpoint("https://server.example/") == "https://server.example"

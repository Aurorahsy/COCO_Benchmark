import pytest

from coco_benchmark.config import load_request_profile


def test_request_config_controls_generation_without_dataset_changes(tmp_path) -> None:
    path = tmp_path / "request.yaml"
    path.write_text(
        "generation:\n"
        "  max_output_tokens: 512\n"
        "  temperature: 0.0\n"
        "  ignore_eos: true\n"
        "  stop: [END]\n"
        "tools:\n"
        "  mode: none\n"
        "response:\n"
        "  stream: true\n"
        "  include_usage: true\n",
        encoding="utf-8",
    )

    profile = load_request_profile(path)

    assert profile.sampling.max_output_tokens == 512
    assert profile.sampling.ignore_eos is True
    assert profile.tool_choice == "none"
    assert profile.stop == ("END",)


def test_request_config_rejects_unknown_generation_parameter(tmp_path) -> None:
    path = tmp_path / "request.yaml"
    path.write_text("generation:\n  unknown: true\n", encoding="utf-8")

    with pytest.raises(ValueError, match="unknown generation fields"):
        load_request_profile(path)


def test_request_config_rejects_non_streaming_response(tmp_path) -> None:
    path = tmp_path / "request.yaml"
    path.write_text("response:\n  stream: false\n", encoding="utf-8")

    with pytest.raises(ValueError, match="stream=false"):
        load_request_profile(path)

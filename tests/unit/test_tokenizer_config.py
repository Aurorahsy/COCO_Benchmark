from pathlib import Path
from types import SimpleNamespace

import pytest

from coco_benchmark.workload.synthetic import load_build_config
from coco_benchmark.workload.tokenization import create_tokenizer


def test_local_model_path_is_resolved_relative_to_yaml(tmp_path: Path) -> None:
    model_directory = tmp_path / "models" / "tokenizer"
    model_directory.mkdir(parents=True)
    config_path = tmp_path / "dataset.yaml"
    config_path.write_text(
        "dataset:\n  tokenization:\n    backend: huggingface\n    model_path: models/tokenizer\n",
        encoding="utf-8",
    )

    config = load_build_config(config_path)

    assert config["dataset"]["tokenization"]["_resolved_model_path"] == str(
        model_directory.resolve()
    )


def test_huggingface_rejects_model_and_model_path_together() -> None:
    with pytest.raises(ValueError, match="only one"):
        create_tokenizer(
            {
                "backend": "huggingface",
                "model": "org/model",
                "model_path": "local/model",
            }
        )


def test_local_tokenizer_fingerprint_does_not_expose_absolute_path(
    tmp_path: Path, monkeypatch
) -> None:
    class FakeTokenizer:
        chat_template = "example-template"

    fake_auto_tokenizer = SimpleNamespace(from_pretrained=lambda *args, **kwargs: FakeTokenizer())
    monkeypatch.setitem(
        __import__("sys").modules,
        "transformers",
        SimpleNamespace(AutoTokenizer=fake_auto_tokenizer),
    )
    local_path = tmp_path / "private" / "model"
    local_path.mkdir(parents=True)

    tokenizer = create_tokenizer(
        {
            "backend": "huggingface",
            "model_path": "private/model",
            "_resolved_model_path": str(local_path),
        }
    )

    assert tokenizer.fingerprint.startswith("huggingface:local:model:")
    assert str(tmp_path) not in tokenizer.fingerprint

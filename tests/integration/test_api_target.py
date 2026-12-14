import json
import sys

import httpx
import pytest

from coco_benchmark.cli.main import main
from coco_benchmark.config.connection import normalize_endpoint, resolve_api_key
from coco_benchmark.metrics.offline import inspect_run
from coco_benchmark.workload.synthetic import build_protocol_dataset


@pytest.mark.parametrize(
    "value",
    [
        "https://user:pw@host/v1",
        "https://host/?key=secret",
        "ftp://host",
        "https://host:abc",
        "http://host#secret",
    ],
)
def test_invalid_urls(value):
    with pytest.raises(ValueError):
        normalize_endpoint(value)


def test_secret_sources(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "implicit-key")
    assert resolve_api_key() == "implicit-key"
    assert resolve_api_key(disabled=True) is None
    with pytest.raises(ValueError):
        resolve_api_key(env="MISSING_TEST_KEY")
    key = tmp_path / "key"
    key.write_text("example-key\n")
    assert resolve_api_key(file=key) == "example-key"
    key.write_text("example\nkey")
    with pytest.raises(ValueError):
        resolve_api_key(file=key)
    monkeypatch.setattr("coco_benchmark.config.connection.getpass", lambda _: "hidden")
    assert resolve_api_key(prompt=True) == "hidden"


@pytest.mark.parametrize("exact", [True, False])
def test_target_budget_and_redaction(tmp_path, monkeypatch, capsys, exact):
    secret = "synthetic-auth-test"
    monkeypatch.setenv("COCO_TEST_TOKEN", secret)
    data = tmp_path / "data"
    build_protocol_dataset(
        {
            "shape": {"mode": "single", "requests": 2},
            "timing": {"mode": "steady", "requests_per_second": 100},
        },
        data,
        "openai-chat",
        "qa",
    )
    profile = tmp_path / "request.yaml"
    profile.write_text("output: {mode: sequence, caps: [17, 33]}\n")
    calls = []

    def handler(request):
        assert request.headers["authorization"] == "Bearer " + secret
        if request.method == "GET":
            assert not exact and request.url.path == "/gateway/v1/models"
            return httpx.Response(200, json={"data": [{"id": "demo"}]})
        assert request.url.path == ("/custom/generate" if exact else "/gateway/v1/chat/completions")
        body = json.loads(request.content)
        assert body["model"] == "demo"
        calls.append(body["max_tokens"])
        return httpx.Response(401, text="invalid token " + secret)

    original = httpx.AsyncClient
    monkeypatch.setattr(
        httpx, "AsyncClient", lambda **kw: original(transport=httpx.MockTransport(handler), **kw)
    )
    target = (
        ["openai-chat", "--api-url", "https://example.test/custom/generate", "--model", "demo"]
        if exact
        else ["https://example.test/gateway/v1/chat/completions", "openai-chat"]
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "coco-benchmark",
            "run",
            *target,
            "--dataset",
            str(data),
            "--dataset-id",
            "qa",
            "--api-key-env",
            "COCO_TEST_TOKEN",
            "--request-config",
            str(profile),
            "--run-id",
            "result",
            "--output-dir",
            str(tmp_path),
        ],
    )
    assert main() == 1
    assert calls == [17, 33]
    captured = capsys.readouterr()
    assert secret not in captured.out + captured.err
    output = tmp_path / "result"
    assert all(secret.encode() not in path.read_bytes() for path in output.iterdir())
    rows = [json.loads(line) for line in (output / "requests.jsonl").read_text().splitlines()]
    assert [row["max_output_tokens"] for row in rows] == calls
    assert inspect_run(output)["status"] == "verified"

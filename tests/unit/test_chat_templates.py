import sys
from types import SimpleNamespace

import pytest

from coco_benchmark.config.steady import load_tokenizer, prepare
from coco_benchmark.ui.studio import Studio
from coco_benchmark.workload.tokenization import deepseek_v4 as v4


class Codec:
    chat_template = None

    def get_vocab(self):
        return {
            marker: i
            for i, marker in enumerate(
                [v4.BOS, v4.EOS, v4.DSML, v4.USER, v4.ASSISTANT, v4.END_THINK]
            )
        }

    def encode(self, text, *, add_special_tokens):
        assert add_special_tokens is False
        return list(text)


@pytest.fixture
def codec(monkeypatch, tmp_path):
    factory = SimpleNamespace(from_pretrained=lambda *a, **kw: Codec())
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(AutoTokenizer=factory))
    (tmp_path / "config.json").write_text('{"model_type":"deepseek_v4"}')
    return tmp_path


def test_auto_v4_no_download_for_text(codec):
    tok = load_tokenizer({"path": "."}, codec)
    assert "deepseek-v4-chat-v1" in tok.fingerprint
    assert not tok.production_grade
    ids = tok.token_ids([{"role": "user", "content": "你好"}], [])
    assert "".join(ids) == v4.BOS + v4.USER + "你好" + v4.ASSISTANT + v4.END_THINK


def test_function_args_order_and_results(codec, monkeypatch):
    monkeypatch.setattr(v4, "_load_instructions", lambda *args: "schema={tool_schemas}")
    tok = load_tokenizer({"path": "."}, codec)
    history = [
        {"role": "system", "content": "guide"},
        {"role": "user", "content": "check"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "a",
                    "function": {"name": "find", "arguments": '{"query":"信息","count":2}'},
                },
                {"id": "b", "function": {"name": "find", "arguments": {"available": True}}},
            ],
        },
        {"role": "tool", "tool_call_id": "b", "content": "second"},
        {"role": "tool", "tool_call_id": "a", "content": "first"},
        {"role": "user", "content": "continue"},
    ]
    prompt = "".join(tok.token_ids(history, [{"name": "find", "parameters": {"type": "object"}}]))
    assert 'schema={"name": "find"' in prompt
    assert 'name="query" string="true">信息' in prompt
    assert 'name="count" string="false">2' in prompt
    assert 'name="available" string="false">true' in prompt
    assert prompt.index("first") < prompt.index("second") < prompt.index("continue")
    assert prompt.count(v4.BOS) == 1 and prompt.count(v4.EOS) == 1
    assert prompt.count(v4.USER) == 2


def test_unknown_template_and_local_override(codec):
    (codec / "config.json").write_text('{"model_type":"unknown"}')
    with pytest.raises(ValueError, match="缺少聊天模板"):
        load_tokenizer({"path": "."}, codec)
    (codec / "example.jinja").write_text("{{ messages[0].content }}")
    tok = load_tokenizer({"path": ".", "template_path": "example.jinja"}, codec)
    assert tok.counting_mode == "本地聊天模板"
    with pytest.raises(ValueError, match="conflicts"):
        load_tokenizer({"path": ".", "template_path": "example.jinja", "body_only": True}, codec)


def test_untrusted_instruction_file_rejected(codec):
    with pytest.raises(ValueError, match="校验失败"):
        v4._instructions(b"not the pinned file")
    with pytest.raises(ValueError, match="离线工具计数"):
        v4.V4Chat(codec, None).render([{"role": "user", "content": "hello"}], [{"name": "search"}])


def test_studio_body_only_explicit_no_history(tmp_path, monkeypatch):
    hub = pytest.importorskip("huggingface_hub")
    codec = pytest.importorskip("tokenizers")
    vocab = codec.Tokenizer(codec.models.WordLevel({"unknown": 0}, unk_token="unknown"))
    vocab.save(str(tmp_path / "tokenizer.json"))
    monkeypatch.setattr(hub, "snapshot_download", lambda **kw: str(tmp_path))
    app = Studio(tmp_path, [])
    raw = {"model": "demo", "tokenizer": {"repo": "org/model", "body_only": True}}
    exp = prepare(raw)
    assert "仅正文" in exp.preview()["counting_mode"]
    with pytest.raises(ValueError, match="仅正文模式"):
        app.post("/preview", {**raw, "context": {"history": [{"role": "user", "content": "x"}]}})
    with pytest.raises(ValueError, match="repository"):
        app.post("/preview", {**raw, "tokenizer": {"repo": "org/model", "template_path": "bad"}})

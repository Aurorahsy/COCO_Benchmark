"""Text and function messages in the DeepSeek V4 non-thinking chat format.

Format reference: https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/tree/main/encoding
Only the fixed tool instruction string is read from the upstream artifact.
"""

import json
from hashlib import sha256
from itertools import groupby
from pathlib import Path

from coco_benchmark.domain.chat import tool_calls, tool_schema

REVISION = "b5968e9190ef611bbf34a7229255be88a0e937c1"
DIGEST = "bdbd57c132a1b3725042323d02b98b9d1df28e5f388f134399555d041f5055e0"
RESOURCE = "encoding/encoding_dsv4.py"
BOS = "<｜begin▁of▁sentence｜>"
EOS = "<｜end▁of▁sentence｜>"
USER = "<｜User｜>"
ASSISTANT = "<｜Assistant｜>"
DSML = "｜DSML｜"
END_THINK = "</think>"


def matches(model, vocab):
    config = Path(model) / "config.json"
    if config.is_file():
        family = json.loads(config.read_text("utf-8")).get("model_type")
        if family != "deepseek_v4":
            return False
    elif model.lower() not in {"deepseek-ai/deepseek-v4-pro", "deepseek-ai/deepseek-v4-flash"}:
        return False
    return all(token in vocab for token in (BOS, EOS, USER, ASSISTANT, DSML, END_THINK))


def _instructions(raw):
    # Never import, compile or evaluate a repository file.
    if sha256(raw).hexdigest() != DIGEST:
        raise ValueError("DeepSeek V4 工具提示文件校验失败，请检查固定版本。")
    return raw.decode().split('TOOLS_TEMPLATE = """', 1)[1].split('"""', 1)[0]


def _load_instructions(model, hub):
    local = Path(model) / RESOURCE
    if local.is_file():
        raw = local.read_bytes()
        if sha256(raw).hexdigest() == DIGEST:
            return _instructions(raw)
    if hub is None:
        raise ValueError(f"离线工具计数需要固定版本 {REVISION} 的 {RESOURCE}，请放入词表目录。")
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import HfHubHTTPError, LocalEntryNotFoundError

    try:
        path = hf_hub_download(
            "deepseek-ai/DeepSeek-V4-Pro", RESOURCE, revision=REVISION, token=False, **hub
        )
    except (OSError, HfHubHTTPError, LocalEntryNotFoundError) as exc:
        raise ValueError("无法读取 DeepSeek V4 工具提示，请检查仓库连接或本地缓存。") from exc
    return _instructions(Path(path).read_bytes())


def _dsml(tag, text, attrs=""):
    return f"<{DSML}{tag}{attrs}>\n{text}\n</{DSML}{tag}>"


def _calls(calls):
    invokes = []
    for call in tool_calls(calls, template=True):
        fn = call["function"]
        params = []
        for key, value in fn["arguments"].items():
            string = isinstance(value, str)
            encoded = value if string else json.dumps(value, ensure_ascii=False)
            params.append(
                f'<{DSML}parameter name="{key}" string="{str(string).lower()}">'
                f"{encoded}</{DSML}parameter>"
            )
        invokes.append(_dsml("invoke", "\n".join(params), f' name="{fn["name"]}"'))
    return "\n\n" + _dsml("tool_calls", "\n".join(invokes))


class V4Chat:
    def __init__(self, model, hub):
        self.model = model
        self.hub = hub
        self.instructions = None

    def render(self, messages, tools):
        # The benchmark always requests a continuation of a final user turn.
        if not messages or messages[-1]["role"] != "user":
            raise ValueError("DeepSeek V4 压测输入须以用户消息结束。")
        parts = [BOS]
        if messages[0]["role"] == "system":
            parts.append(messages[0]["content"])
            messages = messages[1:]
        if tools:
            if self.instructions is None:
                self.instructions = _load_instructions(self.model, self.hub)
            schemas = [json.dumps(tool_schema(t)["function"], ensure_ascii=False) for t in tools]
            parts.append(
                "\n\n"
                + self.instructions.format(
                    dsml_token=DSML,
                    thinking_start_token="<think>",
                    thinking_end_token=END_THINK,
                    tool_schemas="\n".join(schemas),
                )
            )
        order = {}
        for assistant, turn in groupby(messages, key=lambda m: m["role"] == "assistant"):
            if assistant:
                for m in turn:
                    calls = m.get("tool_calls", ())
                    order = {call["id"]: i for i, call in enumerate(calls)}
                    parts.extend([m.get("content") or "", _calls(calls) if calls else "", EOS])
                continue
            blocks = list(turn)
            results = sorted(
                (m for m in blocks if m["role"] == "tool"), key=lambda m: order[m["tool_call_id"]]
            )
            results = iter(results)
            content = []
            for m in blocks:
                if m["role"] == "user":
                    content.append(m["content"])
                elif m["role"] == "tool":
                    content.append("<tool_result>" + next(results)["content"] + "</tool_result>")
                else:
                    raise ValueError("DeepSeek V4 仅支持开头的系统消息及用户、助手、工具消息。")
            parts.extend([USER, "\n\n".join(content), ASSISTANT, END_THINK])
        return "".join(parts)

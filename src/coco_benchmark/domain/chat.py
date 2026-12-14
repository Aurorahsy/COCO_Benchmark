"""Normalize tool declarations and call history for OpenAI and chat templates."""

import json
from collections.abc import Mapping


def tool_schema(tool):
    fn = tool.get("function", tool)
    if (
        tool.get("type", "function") != "function"
        or not isinstance(fn, Mapping)
        or not fn.get("name")
    ):
        raise ValueError("expected function schema")
    if set(fn) - {"name", "description", "parameters", "strict"}:
        raise ValueError("unsupported function schema fields")
    normalized = {
        "name": fn["name"],
        "description": fn.get("description", ""),
        "parameters": fn.get("parameters", {}),
    }
    if "strict" in fn:
        normalized["strict"] = fn["strict"]
    return {"type": "function", "function": normalized}


def tool_calls(calls, *, template=False):
    result = []
    for call in calls:
        fn = call["function"]
        args = fn["arguments"]
        parsed = json.loads(args) if isinstance(args, str) else args
        if (
            call.get("type", "function") != "function"
            or not call.get("id")
            or not fn.get("name")
            or not isinstance(parsed, dict)
        ):
            raise ValueError("expected tool call id, name and JSON object arguments")
        if not isinstance(args, str):
            args = json.dumps(parsed, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        result.append(
            {
                "id": call["id"],
                "type": "function",
                "function": {"name": fn["name"], "arguments": parsed if template else args},
            }
        )
    return result


def history_messages(messages):
    pending = set()
    out = []
    for m in messages:
        role = m["role"]
        if role not in ("system", "user", "assistant", "tool") or set(m) - {
            "role",
            "content",
            "tool_call_id",
            "tool_calls",
            "name",
        }:
            raise ValueError("invalid history message")
        record = dict(m)
        if role == "tool":
            if m.get("tool_call_id") not in pending:
                raise ValueError("unmatched tool_call_id")
            pending.remove(m["tool_call_id"])
        elif pending or "tool_call_id" in m:
            raise ValueError("expected matching tool results")
        if "tool_calls" in m:
            if role != "assistant" or not m["tool_calls"]:
                raise ValueError("expected assistant tool calls")
            record["tool_calls"] = tool_calls(m["tool_calls"])
            for call in record["tool_calls"]:
                if call["id"] in pending:
                    raise ValueError("duplicate tool call id")
                pending.add(call["id"])
            if record.get("content") is None:
                record["content"] = ""
        if not isinstance(record.get("content"), str):
            raise TypeError("history content must be a string")
        out.append(record)
    if pending:
        raise ValueError("missing tool results")
    return out

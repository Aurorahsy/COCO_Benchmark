"""Compile independent message sources into complete, non-executing tool histories."""

from coco_benchmark.domain.chat import history_messages, tool_schema


def composition(raw, plan):
    texts = raw.get("texts", [])
    if (
        not isinstance(texts, list)
        or ("texts" in raw and not texts)
        or any(not isinstance(text, str) or not text.strip() for text in texts)
    ):
        raise ValueError("texts 需要非空文本列表，每行一条")
    if any("\n" in text or "\r" in text for text in texts):
        raise ValueError("每条测量文本请使用单行")
    if len(texts) > plan.total - plan.warmup:
        raise ValueError(
            f"有 {len(texts)} 条文本，测量请求不足。请将总条数设为至少 {len(texts) + plan.warmup}"
        )
    ctx = raw.get("context", {})
    if not isinstance(ctx, dict) or set(ctx) - {"tools", "history", "auto", "grow"}:
        raise ValueError("context 只支持 tools、history、auto 和 grow")
    if any(type(ctx.get(k, False)) is not bool for k in ("auto", "grow")):
        raise ValueError("auto 和 grow 须为布尔值")
    tools, history = ctx.get("tools", []), ctx.get("history", [])
    if not isinstance(tools, list) or not isinstance(history, list):
        raise TypeError("tools 和 history 须为数组")
    if ctx.get("auto"):
        if tools or history:
            raise ValueError("请选择自动生成或手写工具 JSON")
        tools = [
            {
                "name": "lookup",
                "parameters": {},
            }
        ]
        history = [
            {"role": "user", "content": "Look up records."},
            {
                "role": "assistant",
                "tool_calls": [
                    {"id": "c1", "function": {"name": "lookup", "arguments": {"id": 1}}}
                ],
            },
            {"role": "tool", "tool_call_id": "c1", "content": '{"value":1}'},
        ]
    try:
        tools = [tool_schema(t) for t in tools]
        history = history_messages(history)
    except (KeyError, AttributeError, TypeError) as exc:
        raise ValueError("请检查工具定义、调用参数和返回消息") from exc
    if ctx.get("grow"):
        if plan.session_turns > 1:
            raise ValueError("连续会话使用真实回复，请关闭分阶段追加模拟工具历史")
        if not plan.stages:
            raise ValueError("工具历史逐阶段追加需要启用输入渐进增长")
        if not any(m.get("tool_calls") for m in history):
            raise ValueError("逐阶段追加需要完整的工具调用历史和返回")
        if any(m["role"] == "system" for m in history[1:]):
            raise ValueError("渐进历史仅允许开头出现一次 system 消息")
    return {
        "texts": texts,
        "tools": tools,
        "history": history,
        "grow": ctx.get("grow", False),
        "auto": ctx.get("auto", False),
    }


def stage_history(context, step):
    """Keep one leading system message. Repeat only complete call/result blocks."""
    history = context.get("history", [])
    if not context.get("grow"):
        return history
    head = int(history[0]["role"] == "system")
    out = history[:head]
    for i in range(1, step + 1):
        for message in history[head:]:
            m = message.copy()
            if m.get("tool_calls"):
                m["tool_calls"] = [{**call, "id": f"s{i}_{call['id']}"} for call in m["tool_calls"]]
                if context.get("auto"):
                    m["tool_calls"][0]["function"] = {
                        "name": "lookup",
                        "arguments": f'{{"id":{i}}}',
                    }
            if m["role"] == "tool":
                m["tool_call_id"] = f"s{i}_{m['tool_call_id']}"
                if context.get("auto"):
                    m["content"] = f'{{"value":{i}}}'
            if context.get("auto") and m["role"] == "user" and i > 1:
                continue
            out.append(m)
    return out


def expand_results(history, size):
    """Use identical prior results across stages. Only synthetic results may be padded."""
    if not size:
        return
    for m in history:
        if m["role"] == "tool":
            m["content"] = m["content"][:-1] + ',"records":"' + " item" * size + '"}'


def result_size(context, tokenizer, plan, maximum):
    """Reserve room for the stage ID and exact prefix alignment at every step."""
    limit = maximum
    for i, t in enumerate(plan.steps, 1):
        target = plan.prefix(plan.stage_length(maximum, t))
        history = stage_history(context, i)
        probe = [{"role": "user", "content": "Archive f0123456789a-131072-s100: North records"}]
        low, high = 0, min(limit, target // i)
        while low < high:
            mid = (low + high + 1) // 2
            candidate = [m.copy() for m in history]
            expand_results(candidate, mid)
            if tokenizer.count_request(candidate + probe, context["tools"]) <= target - 16:
                low = mid
            else:
                high = mid - 1
        limit = low
        if not limit:
            break
    return limit

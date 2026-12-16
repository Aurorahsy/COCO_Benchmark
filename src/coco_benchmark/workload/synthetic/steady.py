"""Exact token divergence for a shared queue or independent synchronized lanes."""

from itertools import product
from secrets import token_hex
from string import ascii_lowercase

from coco_benchmark.metrics.steady import SteadyPlan
from coco_benchmark.workload.sources.jsonl import parse_request_spec
from coco_benchmark.workload.tokenization import RequestTokenizer

from .composition import expand_results, result_size, stage_history
from .lengths import shared_context
from .single import _fit_question


class PromptTokenizer:
    def __init__(self, base, history, tools):
        self.base, self.history, self.tools = base, history, tools

    def token_ids(self, messages, tools):
        return self.base.token_ids(self.history + list(messages), self.tools)

    def count_request(self, messages, tools):
        return len(self.token_ids(messages, tools))


def build_waves(plan: SteadyPlan, tokenizer: RequestTokenizer, context=None):
    context = context or {}
    texts = context.get("texts", [])
    tools = context.get("tools", [])
    base = tokenizer
    specs = []
    prefixes = set()
    namespace = token_hex(6)
    words = [
        "North",
        "South",
        "East",
        "West",
        "Red",
        "Blue",
        "Green",
        "Tree",
        "House",
        "Road",
        "Lake",
        "Mountain",
        "Water",
        "Fire",
        "Cloud",
        "Sun",
        "Light",
        "City",
        "Book",
        "Apple",
    ]

    # Try more candidate tokens for larger plans. Verify every full prompt below.
    def markers():
        yield from words
        for width in (2, 3):
            yield from map("".join, product(ascii_lowercase, repeat=width))
        # Complete the 20,000-request range even for the simple tokenizer.
        yield from ("z" + "".join(chars) for chars in product(ascii_lowercase, repeat=3))

    pooled = plan.schedule != "waves"
    groups = {}
    for i in range(plan.total):
        groups.setdefault(plan.prefix_group(i), []).append(i)
    result_sizes = {}
    for lane, indices in groups.items():
        length = plan.lengths[indices[0]]
        shared = plan.prefix(length)
        maximum, stage = plan.assignments[indices[0]]
        history = stage_history(context, plan.steps.index(stage) + 1)
        if context.get("grow") and context.get("auto"):
            if maximum not in result_sizes:
                result_sizes[maximum] = result_size(context, base, plan, maximum)
            expand_results(history, result_sizes[maximum])
        calls = sum(len(m.get("tool_calls", ())) for m in history)
        tokenizer = PromptTokenizer(base, history, tools)
        try:
            prefix_text = shared_context(f"{namespace}-{lane}", shared, 0, tokenizer)
        except ValueError as exc:
            raise ValueError(
                f"输入 {maximum} · {stage}% 阶段，前缀预算 {shared} tokens。请检查历史长度和词表。{exc}"
            ) from exc
        prefix = None
        branches = set()
        needed = len(indices)
        built = 0
        for marker in markers():
            # Use a distinct first suffix token even relative to earlier measured requests.
            # Some templates merge spaces or split numbers. Reject collisions before sending.
            probe = tokenizer.token_ids(
                [{"role": "user", "content": prefix_text + marker + " records"}], ()
            )
            if len(probe) <= shared or probe[shared] in branches:
                continue
            index = indices[built]
            row = (index - plan.warmup) % len(texts) if texts and index >= plan.warmup else None
            question = prefix_text + marker
            if row is None:
                question += (
                    " records?"
                    if context.get("auto")
                    else " records were opened. How many were opened?"
                )
            try:
                messages, actual = _fit_question(
                    question, length, 0, tokenizer, ending=texts[row] if row is not None else ""
                )
            except ValueError as exc:
                source = f"文本第 {row + 1} 行" if row is not None else plan.request_id(index)
                raise ValueError(
                    f"{source} 无法放入 {length} tokens，前缀占 {shared}。{exc}"
                ) from exc
            ids = tokenizer.token_ids(messages, ())
            head = tuple(ids[:shared])
            if not built:
                prefix = head
                if any(head[: len(p)] == p or p[: len(head)] == head for p in prefixes):
                    raise ValueError("tokenizer cannot distinguish lane prefixes")
                prefixes.add(head)
            if len(ids) != actual or prefix != head or ids[shared] in branches:
                raise ValueError(
                    f"prefix {lane}, request {built}: tokenizer cannot realize exact "
                    "prefix divergence; reduce rounds or change tokenizer"
                )
            branches.add(ids[shared])
            delta = actual - tokenizer.base.count_request(messages, ()) if tools or history else 0
            wave = plan.group(index)
            specs.append(
                parse_request_spec(
                    {
                        "request_id": plan.request_id(index),
                        "chain_id": plan.request_id(index)
                        if plan.session_turns > 1
                        else f"length{lane}"
                        if plan.grouped
                        else ("shared" if pooled else f"lane{int(lane):03d}"),
                        "messages": history + messages,
                        "tools": tools,
                        "workload_tags": {
                            "prefix_group": str(lane),
                            "wave": str(wave),
                            "history_calls": str(calls),
                            **(
                                {"stage": str(stage), "maximum": str(maximum)}
                                if plan.stages
                                else {}
                            ),
                            **({"text_row": str(row + 1)} if row is not None else {}),
                            "context_delta_tokens": str(delta),
                            "target_tokens": str(actual),
                            "lcp_tokens": str(shared) if wave else "",
                        },
                    }
                )
            )
            built += 1
            if built == needed:
                break
        if built != needed:
            raise ValueError(
                f"当前词表仅找到 {built} 个不同的分支，请减少每个前缀的请求数量或更换词表"
            )
    return sorted(specs, key=lambda r: r.request_id)

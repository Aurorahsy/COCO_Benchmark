"""Exact token divergence for a shared queue or independent synchronized lanes."""

from itertools import product
from secrets import token_hex
from string import ascii_lowercase

from coco_benchmark.metrics.steady import SteadyPlan
from coco_benchmark.workload.sources.jsonl import parse_request_spec
from coco_benchmark.workload.tokenization import RequestTokenizer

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
    history = context.get("history", [])
    tools = context.get("tools", [])
    tokenizer = PromptTokenizer(tokenizer, history, tools)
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
    for i, length in enumerate(plan.lengths):
        lane = length if plan.buckets else (0 if pooled else i % plan.concurrency)
        groups.setdefault(lane, []).append(i)
    for lane, indices in groups.items():
        length = plan.lengths[indices[0]]
        shared = plan.prefix(length)
        context = shared_context(f"{namespace}-{lane}", shared, 0, tokenizer)
        prefix = None
        branches = set()
        needed = len(indices)
        built = 0
        for marker in markers():
            # Use a distinct first suffix token even relative to earlier measured requests.
            # Some templates merge spaces or split numbers. Reject collisions before sending.
            probe = tokenizer.token_ids(
                [{"role": "user", "content": context + marker + " records"}], ()
            )
            if len(probe) <= shared or probe[shared] in branches:
                continue
            question = context + marker + " records were opened. How many were opened?"
            messages, actual = _fit_question(question, length, 0, tokenizer)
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
            index = indices[built]
            wave = plan.group(index)
            specs.append(
                parse_request_spec(
                    {
                        "request_id": plan.request_id(index),
                        "chain_id": f"length{length}"
                        if plan.buckets
                        else ("shared" if pooled else f"lane{lane:03d}"),
                        "messages": history + messages,
                        "tools": tools,
                        "workload_tags": {
                            "prefix_group": str(lane),
                            "wave": str(wave),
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

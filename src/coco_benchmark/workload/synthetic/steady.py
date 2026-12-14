"""One cold anchor per lane. Every continuation diverges at the same token."""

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
    words.extend("".join(pair) for pair in product(ascii_lowercase, repeat=2))
    if plan.rounds >= len(words):
        words.extend("".join(pair) for pair in product(ascii_lowercase, repeat=3))
    for lane in range(plan.concurrency):
        context = shared_context(f"{namespace}-{lane}", plan.shared, 0, tokenizer)
        prefix = None
        branches = set()
        wave = 0
        last_wave = (plan.total - 1 - lane) // plan.concurrency
        for marker in words:
            # Use a distinct first suffix token even relative to earlier measured requests.
            # Some templates merge spaces or split numbers. Reject collisions before sending.
            probe = tokenizer.token_ids(
                [{"role": "user", "content": context + marker + " records"}], ()
            )
            if len(probe) <= plan.shared or probe[plan.shared] in branches:
                continue
            question = context + marker + " records were opened. How many were opened?"
            messages, actual = _fit_question(question, plan.input_tokens, 0, tokenizer)
            ids = tokenizer.token_ids(messages, ())
            head = tuple(ids[: plan.shared])
            if not wave:
                prefix = head
                if head in prefixes:
                    raise ValueError("tokenizer cannot distinguish lane prefixes")
                prefixes.add(head)
            if len(ids) != actual or prefix != head or ids[plan.shared] in branches:
                raise ValueError(
                    f"lane {lane}, wave {wave}: tokenizer cannot realize exact "
                    "prefix divergence; reduce rounds or change tokenizer"
                )
            branches.add(ids[plan.shared])
            delta = actual - tokenizer.base.count_request(messages, ()) if tools or history else 0
            specs.append(
                parse_request_spec(
                    {
                        "request_id": f"w{wave:03d}-lane{lane:03d}",
                        "chain_id": f"lane{lane:03d}",
                        "messages": history + messages,
                        "tools": tools,
                        "workload_tags": {
                            "prefix_group": str(lane),
                            "wave": str(wave),
                            "context_delta_tokens": str(delta),
                            "target_tokens": str(actual),
                            "lcp_tokens": str(plan.shared) if wave else "",
                        },
                    }
                )
            )
            wave += 1
            if wave > last_wave:
                break
        if wave <= last_wave:
            raise ValueError(f"only {wave - 1} distinct rounds available; reduce rounds")
    return sorted(specs, key=lambda r: r.request_id)

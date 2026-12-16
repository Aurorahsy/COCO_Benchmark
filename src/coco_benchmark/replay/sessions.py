"""Live text sessions. Each chain receives only its own prior assistant response."""

import asyncio
from dataclasses import replace
from time import perf_counter_ns

from coco_benchmark.workload.sources.jsonl import parse_request_spec
from coco_benchmark.workload.synthetic.single import _fit_question
from coco_benchmark.workload.synthetic.steady import PromptTokenizer


class Sessions:
    def __init__(self, exp):
        self.plan = exp.plan
        self.tokenizer = exp.tokenizer
        self.tools = exp.context["tools"]
        self.texts = exp.context["texts"]
        self.needed = set(self.plan.parents.values())
        self.next = {}
        self.blocked = {}

    def finish(self, i, spec, response, terminal):
        if i not in self.needed:
            return
        if response.error_category or not response.text or response.tool_calls:
            self.next[i] = (terminal, None)
            return
        history = []
        for m in spec.payload.messages:
            item = {"role": m.role.value, "content": m.content[0].value}
            if m.tool_calls:
                item["tool_calls"] = list(m.tool_calls)
            if m.tool_call_id:
                item["tool_call_id"] = m.tool_call_id
            if m.name:
                item["name"] = m.name
            history.append(item)
        history.append({"role": "assistant", "content": response.text})
        self.next[i] = (terminal, history)

    async def continuation(self, i, spec, requests):
        parent = self.plan.parents[i]
        terminal, history = self.next.pop(parent, (0, None))
        if not history:
            self.blocked[spec.request_id] = "parent_unavailable"
            return None
        remaining = (terminal + self.plan.think_ms * 1_000_000 - perf_counter_ns()) / 1e9
        if remaining > 0:
            await asyncio.sleep(remaining)
        text = (
            self.texts[(i - self.plan.warmup) % len(self.texts)]
            if self.texts
            else "Continue with the next record."
        )
        counter = PromptTokenizer(self.tokenizer, history, self.tools)
        messages = [{"role": "user", "content": text}]
        length = counter.count_request(messages, ())
        if self.plan.stages and length < self.plan.lengths[i]:
            try:
                messages, length = _fit_question("", self.plan.lengths[i], 0, counter, ending=text)
            except ValueError:
                self.blocked[spec.request_id] = "stage_does_not_fit"
                return None
        if length > self.plan.session_limit:
            self.blocked[spec.request_id] = "session_limit"
            return None
        payload = parse_request_spec(
            {
                "request_id": spec.request_id,
                "chain_id": spec.chain_id,
                "messages": history + messages,
                "tools": self.tools,
            }
        ).payload
        return replace(
            spec,
            payload=payload,
            parent_request_id=requests[parent].request_id,
            chain_id=requests[parent].chain_id,
            workload_tags={
                **spec.workload_tags,
                "parent": requests[parent].request_id,
                "actual_input": str(length),
                "lcp_tokens": "",
            },
        )

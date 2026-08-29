import unittest

from coco_benchmark.domain.request import (
    CanonicalRequest,
    ContentKind,
    ContentPart,
    Message,
    Role,
    SamplingIntent,
)
from coco_benchmark.domain.workload import ExpectedOutputShape, OutputKind, RequestSpec
from coco_benchmark.replay.affinity import Replica, StickyHashPolicy


def request(request_id: str, chain_id: str) -> RequestSpec:
    payload = CanonicalRequest(
        "model",
        (Message(Role.USER, (ContentPart(ContentKind.TEXT, "hello"),)),),
        SamplingIntent(16),
    )
    return RequestSpec(request_id, chain_id, 0, payload, ExpectedOutputShape(OutputKind.TEXT))


class AffinityPolicyTests(unittest.TestCase):
    def test_sticky_policy_keeps_chain_on_same_replica(self) -> None:
        replicas = [Replica("a", "http://a"), Replica("b", "http://b")]
        policy = StickyHashPolicy()
        self.assertEqual(
            policy.select(request("1", "chain"), replicas),
            policy.select(request("2", "chain"), replicas),
        )

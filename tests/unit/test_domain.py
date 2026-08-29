import unittest

from coco_benchmark.domain.request import (
    CanonicalRequest,
    ContentKind,
    ContentPart,
    Message,
    ResponseFormat,
    Role,
    SamplingIntent,
)


class DomainContractTests(unittest.TestCase):
    def test_sampling_intent_rejects_non_positive_output_limit(self) -> None:
        with self.assertRaises(ValueError):
            SamplingIntent(max_output_tokens=0)

    def test_json_schema_request_requires_schema(self) -> None:
        message = Message(Role.USER, (ContentPart(ContentKind.TEXT, "hello"),))
        with self.assertRaises(ValueError):
            CanonicalRequest(
                model_ref="model",
                messages=(message,),
                sampling=SamplingIntent(max_output_tokens=32),
                response_format=ResponseFormat.JSON_SCHEMA,
            )

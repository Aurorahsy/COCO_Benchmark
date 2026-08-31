from coco_benchmark.domain.request import (
    CanonicalRequest,
    ContentKind,
    ContentPart,
    Message,
    Role,
    SamplingIntent,
)
from coco_benchmark.replay import RuntimeTarget, assemble_request


def test_runtime_target_materializes_model_independent_request() -> None:
    template = CanonicalRequest(
        model_ref=None,
        messages=(Message(Role.USER, (ContentPart(ContentKind.TEXT, "hello"),)),),
        sampling=SamplingIntent(8),
    )

    assembled = assemble_request(template, RuntimeTarget("http://localhost:8000", "model-a"))

    assert template.model_ref is None
    assert assembled.model_ref == "model-a"
    assert assembled.tool_choice == template.tool_choice

    overridden = assemble_request(
        template,
        RuntimeTarget("http://localhost:8000", "model-a", tool_choice="none"),
    )
    assert overridden.tool_choice == "none"

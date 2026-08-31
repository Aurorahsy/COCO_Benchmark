from coco_benchmark.domain.request import (
    CanonicalRequest,
    ContentKind,
    ContentPart,
    Message,
    RequestProfile,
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
        RuntimeTarget(
            "http://localhost:8000",
            "model-a",
            RequestProfile(tool_choice="none"),
        ),
    )
    assert overridden.tool_choice == "none"


def test_request_profile_injects_fixed_output_settings() -> None:
    template = CanonicalRequest(
        model_ref=None,
        messages=(Message(Role.USER, (ContentPart(ContentKind.TEXT, "hello"),)),),
    )
    profile = RequestProfile(sampling=SamplingIntent(512, ignore_eos=True), stop=("END",))

    assembled = assemble_request(template, RuntimeTarget("http://test", "model-a", profile))

    assert assembled.sampling.max_output_tokens == 512
    assert assembled.sampling.ignore_eos is True
    assert assembled.stop == ("END",)

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelConfig:
    name: str
    model_id: str
    api: str
    reasoning_effort: str | None
    reasoning_verified: str
    input_price: float | None = None
    cached_input_price: float | None = None
    output_price: float | None = None
    max_output_tokens: int = 8192


MODELS = {
    # IDs and prices verified on 2026-12-07:
    # https://docs.mistral.ai/models/mistral-large-4-0
    # https://docs.mistral.ai/models/zai-glm-5-4
    # https://docs.mistral.ai/inference/pricing
    "mistral-large-4": ModelConfig(
        name="mistral-large-4",
        model_id="mistral-large-4-0",
        api="mistral",
        reasoning_effort="medium",
        reasoning_verified="verified low/medium/high: https://docs.mistral.ai/inference/conversations/reasoning",
        input_price=0.70,
        cached_input_price=0.07,
        output_price=2.10,
        max_output_tokens=8192,
    ),
    "glm-5.4": ModelConfig(
        name="glm-5.4",
        model_id="zai-glm-5-4",
        api="mistral",
        reasoning_effort="high",
        reasoning_verified="high accepted in live Mistral smoke run on 2026-12-07; docs did not list GLM-specific values",
        input_price=1.40,
        cached_input_price=0.14,
        output_price=4.40,
        max_output_tokens=8192,
    ),
    "orchestrator-8b": ModelConfig(
        name="orchestrator-8b",
        model_id="nvidia/Nemotron-Orchestrator-8B",
        api="vllm",
        reasoning_effort=None,
        reasoning_verified="not applicable; vLLM reasoning parser qwen3",
        max_output_tokens=4096,
    ),
}


def get_model(name):
    return MODELS[name]

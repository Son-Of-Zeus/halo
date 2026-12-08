from dataclasses import dataclass

# One shared output limit per assistant turn. It is used by every run config below
# (teacher, base eval, final eval) and by the training-data filter in weditor/filters.py.
STUDENT_MAX_OUTPUT_TOKENS = 8192
# Orchestrator-8B (Qwen3-8B based) context window, as served by vLLM --max-model-len.
CONTEXT_WINDOW_TOKENS = 40960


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
    max_output_tokens: int = STUDENT_MAX_OUTPUT_TOKENS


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
        max_output_tokens=STUDENT_MAX_OUTPUT_TOKENS,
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
        max_output_tokens=STUDENT_MAX_OUTPUT_TOKENS,
    ),
    "orchestrator-8b": ModelConfig(
        name="orchestrator-8b",
        model_id="nvidia/Nemotron-Orchestrator-8B",
        api="vllm",
        reasoning_effort=None,
        reasoning_verified="not applicable; vLLM reasoning parser qwen3",
        max_output_tokens=STUDENT_MAX_OUTPUT_TOKENS,
    ),
}


def get_model(name):
    return MODELS[name]

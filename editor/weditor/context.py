"""Prompt-budget rules for the weight-editor episodes.

Orchestrator-8B has a 40,960-token context. One turn may produce up to 8,192 tokens, so the
prompt must stay below 40,960 - 8,192 = 32,768. We start shortening at 28,000, which leaves
about 4.7k tokens of room for the next tool result.

`fit_context` is the single code path used by every run (teacher, base eval, final eval).
`prompt_tokens_by_turn` is the offline check used by the dataset builder.
"""
from functools import lru_cache

from weditor.models import CONTEXT_WINDOW_TOKENS, STUDENT_MAX_OUTPUT_TOKENS

HARD_PROMPT_LIMIT = CONTEXT_WINDOW_TOKENS - STUDENT_MAX_OUTPUT_TOKENS  # 32,768
TRUNCATION_THRESHOLD = 28_000
KEEP_RECENT_TOOL_OUTPUTS = 2
PLACEHOLDER = "[older output removed; run the tool again if you need it]"
TOKENIZER_ID = "nvidia/Nemotron-Orchestrator-8B"  # public tokenizer and chat template only; no weights


@lru_cache(maxsize=1)
def orchestrator_tokenizer(model_id=TOKENIZER_ID):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model_id)


def count_prompt_tokens(messages, tools, tokenizer=None):
    """Tokens of the prompt exactly as the model receives it: system prompt, tool
    definitions, history and the generation prompt, rendered by Orchestrator's chat template."""
    tok = tokenizer or orchestrator_tokenizer()
    encoded = tok.apply_chat_template(messages, tools=tools, tokenize=True, add_generation_prompt=True)
    ids = encoded["input_ids"] if hasattr(encoded, "keys") and "input_ids" in encoded else encoded
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    return len(ids)


def make_token_counter(tools, tokenizer=None):
    """Return count(messages) -> int. Always uses Orchestrator's tokenizer, whichever model runs."""
    return lambda messages: count_prompt_tokens(messages, tools, tokenizer)


def fit_context(messages, count, threshold=TRUNCATION_THRESHOLD, keep_recent=KEEP_RECENT_TOOL_OUTPUTS, placeholder=PLACEHOLDER):
    """Shorten `messages` in place until the prompt is at most `threshold` tokens.

    Replaces the OLDEST tool outputs, one at a time, with `placeholder`. The `keep_recent`
    most recent tool outputs are never cut. An output that is not longer than the placeholder
    is skipped (replacing it would not save tokens).

    Returns {"tokens": int, "overflow": bool, "events": [...]}. `overflow` is True when the
    prompt is still over `threshold` and nothing more can be cut; the caller stops the episode.
    """
    tokens = count(messages)
    events = []
    while tokens > threshold:
        tool_idx = [i for i, m in enumerate(messages) if m.get("role") == "tool"]
        protected = set(tool_idx[-keep_recent:]) if keep_recent > 0 else set()
        candidate = next(
            (i for i in tool_idx if i not in protected and messages[i].get("content") != placeholder and len(messages[i].get("content") or "") > len(placeholder)),
            None,
        )
        if candidate is None:
            return {"tokens": tokens, "overflow": True, "events": events}
        before = tokens
        messages[candidate] = dict(messages[candidate], content=placeholder)
        tokens = count(messages)
        events.append({"message_index": candidate, "tool": messages[candidate].get("name"), "tokens_before": before, "tokens_after": tokens})
    return {"tokens": tokens, "overflow": False, "events": events}


def trace_training_messages(trace):
    """Messages of a trace as one SFT row shows them (assistant reasoning included)."""
    from weditor.runner import export_sft_row

    return export_sft_row(trace)["messages"]


def prompt_tokens_by_turn(messages, tools, tokenizer=None, last_only=True):
    """Prompt size before each assistant turn of `messages`: [(message_index, tokens), ...].

    The prompt only grows as messages are appended, so the last assistant turn has the
    largest prompt; `last_only=True` (default) measures just that one, which is much faster.
    """
    idx = [i for i, m in enumerate(messages) if m.get("role") == "assistant"]
    if last_only:
        idx = idx[-1:]
    return [(i, count_prompt_tokens(messages[:i], tools, tokenizer)) for i in idx]


def trace_max_prompt_tokens(trace, tools, tokenizer=None, with_reasoning=True):
    """Largest prompt any assistant turn of `trace` saw. `with_reasoning=True` measures the
    rows as they are trained (earlier reasoning is part of the prompt); False measures only
    the messages the runner sent (no earlier reasoning)."""
    msgs = trace_training_messages(trace) if with_reasoning else trace["messages"]
    rows = prompt_tokens_by_turn(msgs, tools, tokenizer)
    return max((n for _, n in rows), default=0)

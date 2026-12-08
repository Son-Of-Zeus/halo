#!/usr/bin/env python3
"""``mask_assistant_turns_before_nudge``: the ``labels`` a chat row processor emits ignore every assistant completion
span before the row's last "Call a tool, or call submit." nudge, closing token included, and the packed collator's
closing-token restore does not undo it. Rows without a nudge keep labels equal to ``input_ids``."""

import pytest
import torch

from halo.data.completion_spans import (
    PACKED_SPAN_POLICY,
    build_span_labels,
    resolve_completion_spans,
    resolve_span_bounds,
)
from halo.data.pipeline.text_rows import NUDGE_TEXT, nudge_masked_labels, pre_nudge_assistant_ordinals
from halo.data.turn_markers import tokenize_response_template

MARKER = "<|im_start|>assistant\n"


@pytest.fixture(scope="module")
def tokenizer():
    transformers = pytest.importorskip("transformers")
    try:
        return transformers.AutoTokenizer.from_pretrained("nvidia/Nemotron-Orchestrator-8B", local_files_only=True)
    except Exception as error:  # the tokenizer is not cached on this machine
        pytest.skip(f"Orchestrator tokenizer unavailable offline: {error}")


def _conversation(with_nudge=True):
    nudge = [{"role": "user", "content": NUDGE_TEXT}] if with_nudge else []
    return [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "task"},
        {"role": "assistant", "content": "first answer"},
        {"role": "user", "content": "tool result"},
        {"role": "assistant", "content": "second answer"},
        *nudge,
        {"role": "assistant", "content": "third answer"},
    ]


def _ids(tokenizer, conversation):
    return tokenizer(tokenizer.apply_chat_template(conversation, tokenize=False), add_special_tokens=False)[
        "input_ids"
    ]


def _assistant_spans(tokenizer, ids):
    marker = tokenize_response_template(MARKER, tokenizer)
    eos = frozenset({tokenizer.convert_tokens_to_ids("<|im_end|>")})
    bounds = resolve_span_bounds(tokenizer, marker, eos)
    starts, ends = resolve_completion_spans(ids, marker, eos, span_bounds=bounds, **PACKED_SPAN_POLICY)
    return list(zip(starts, ends, strict=True)), eos


def test_ordinals_before_last_nudge():
    assert pre_nudge_assistant_ordinals(_conversation()) == [0, 1]
    assert pre_nudge_assistant_ordinals(_conversation(with_nudge=False)) is None


def test_labels_ignore_pre_nudge_assistant_spans_only(tokenizer):
    conversation = _conversation()
    ids = _ids(tokenizer, conversation)
    spans, eos = _assistant_spans(tokenizer, ids)
    assert len(spans) == 3
    labels = nudge_masked_labels(ids, conversation, tokenizer, eos, MARKER)
    for start, end in spans[:2]:
        assert labels[start : end + 1] == [-100] * (end - start + 1)
    start, end = spans[2]
    assert labels[start : end + 1] == ids[start : end + 1]


def test_rows_without_nudge_keep_input_ids(tokenizer):
    conversation = _conversation(with_nudge=False)
    ids = _ids(tokenizer, conversation)
    _, eos = _assistant_spans(tokenizer, ids)
    assert nudge_masked_labels(ids, conversation, tokenizer, eos, MARKER) == ids


def test_closing_token_restore_keeps_pre_masked_end():
    start, body, end, tail = 1, 6, 4, 7
    ids = torch.tensor([start, body, end, tail])
    pre_masked = torch.tensor([-100, -100, -100, tail])
    spans = ([0], [2])
    assert build_span_labels(pre_masked, ids, spans, restore_end=True).tolist() == [-100, -100, -100, -100]
    assert build_span_labels(ids, ids, spans, restore_end=True).tolist() == [start, body, end, -100]

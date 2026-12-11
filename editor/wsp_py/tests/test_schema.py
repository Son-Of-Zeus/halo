import json
from pathlib import Path

from editor.wsp_py import solver as S
from editor.wsp_py import tasks as T
from editor.wsp_py.env import TOOL_SCHEMAS

DATA = Path(__file__).resolve().parent.parent / "data"


def _validate_row(row):
    assert "prompt" in row and "tools" in row
    msgs = row["prompt"]
    assert msgs[0]["role"] == "system"
    assert msgs[1]["role"] == "user"
    call_ids = {}
    for m in msgs:
        assert m["role"] in {"system", "user", "assistant", "tool"}
        if m["role"] == "assistant":
            assert "content" in m
            if m.get("tool_calls"):
                for tc in m["tool_calls"]:
                    assert tc["type"] == "function"
                    assert isinstance(tc["function"]["arguments"], str)
                    json.loads(tc["function"]["arguments"])  # wire-form JSON
                    assert tc["function"]["name"] in {"run_python", "submit"}
                    call_ids[tc["id"]] = tc["function"]["name"]
        if m["role"] == "tool":
            assert m["tool_call_id"] in call_ids
            assert "content" in m and "name" in m
    # has at least one assistant turn carrying reasoning_content (loss-bearing)
    assert any(m["role"] == "assistant" and m.get("reasoning_content") for m in msgs)
    # tools schema: exactly the two tools
    names = {t["function"]["name"] for t in row["tools"]}
    assert names == {"run_python", "submit"}


def test_built_trace_schema():
    task = T.make_task("repair_unit", 1000, "train")
    msgs, reward, _, _ = S.solve(task)
    row = {"prompt": msgs, "tools": TOOL_SCHEMAS}
    _validate_row(row)


def test_saved_train_jsonl_schema_if_present():
    f = DATA / "sft_train.jsonl"
    if not f.exists():
        return
    n = 0
    with open(f) as fh:
        for line in fh:
            _validate_row(json.loads(line))
            n += 1
    assert n > 0

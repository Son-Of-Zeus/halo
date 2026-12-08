import json

from weditor.filter_traces import filter_traces, main
from weditor.filters import keep_trace


def make_trace(subtype, tool_words=10, reasoning_words=0, reward=1.0, turns=4):
    names = ["describe_network", "run_target", "write_weights", "submit"]
    msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "task"}]
    tr_turns = []
    log = []
    for i in range(turns):
        name = names[min(i, 3)]
        msgs.append({"role": "assistant", "content": "", "tool_calls": [{"id": f"c{i}", "type": "function", "function": {"name": name, "arguments": "{}"}}]})
        msgs.append({"role": "tool", "tool_call_id": f"c{i}", "name": name, "content": " ".join(["w"] * tool_words)})
        tr_turns.append({"turn": i, "content": "", "reasoning": " ".join(["r"] * reasoning_words), "usage": {"completion_tokens": 50}, "truncated": False})
        log.append({"name": name, "args": {}, "result": "x"})
    return {"task_id": f"t-{subtype}-{tool_words}-{reasoning_words}", "subtype": subtype, "category": "repair", "hint": False, "task_text": "task", "messages": msgs, "turns": tr_turns, "env_log": log, "reward": reward, "replay_ok": True}


def sample():
    return [
        make_trace("remove"),                                  # small: kept
        make_trace("remove", tool_words=12000, turns=4),       # tool outputs push the prompt over 28k: dropped
        make_trace("shuffle", reasoning_words=9000, turns=4),  # reasoning in the trained row pushes it over: dropped
        make_trace("shuffle"),                                 # kept
        make_trace("scale", reward=0.5),                       # dropped by the old reward rule, small
        make_trace("scale", tool_words=12000, turns=4),        # over 28k and otherwise fine: dropped
    ]


def test_filter_drops_over_28k_rows_and_does_not_cut_kept_rows():
    traces = sample()
    before = json.dumps(traces, sort_keys=True)
    kept, rep = filter_traces(traces)
    assert json.dumps(traces, sort_keys=True) == before  # inputs untouched
    assert [t["task_id"] for t in kept] == [traces[0]["task_id"], traces[3]["task_id"]]
    assert kept[0] == traces[0] and kept[1] == traces[3]  # kept rows are byte-for-byte the originals
    assert rep["rows_in"] == 6 and rep["rows_kept"] == 2 and rep["rows_dropped"] == 4
    assert rep["dropped_only_by_28k_rule"] == 3  # the reward 0.5 row is dropped by the old rule, not this one
    pt = rep["per_task_type"]
    assert pt["remove"]["total"] == 2 and pt["remove"]["kept"] == 1 and pt["remove"]["dropped_only_by_28k"] == 1
    assert pt["shuffle"]["dropped_only_by_28k"] == 1
    assert pt["scale"]["total"] == 2 and pt["scale"].get("kept", 0) == 0 and pt["scale"]["dropped_only_by_28k"] == 1
    assert pt["shuffle"].get("over_28k_without_reasoning", 0) == 0  # the reasoning-only row is over only as trained
    assert pt["remove"]["over_28k_without_reasoning"] == 1
    assert rep["drop_reasons_all_rows"]["low_reward"] == 1
    assert rep["max_prompt_tokens_over_all_rows"] > 28000


def test_old_filter_rules_still_apply_with_the_8192_limit():
    t = make_trace("remove")
    t["turns"][0]["usage"]["completion_tokens"] = 5000  # fine now (was dropped at the old 4,096 limit)
    assert keep_trace(t)[0]
    t["turns"][0]["usage"]["completion_tokens"] = 8192
    assert not keep_trace(t)[0]


def test_cli_writes_filtered_file_and_prints_counts(tmp_path, capsys):
    src, dst = tmp_path / "in.jsonl", tmp_path / "out.jsonl"
    src.write_text("".join(json.dumps(t) + "\n" for t in sample()))
    main(["--in", str(src), "--out", str(dst)])
    out = capsys.readouterr().out
    assert len(dst.read_text().splitlines()) == 2
    assert "rows in: 6   kept: 2   dropped: 4" in out
    assert "only by 28k" in out and "remove" in out and "shuffle" in out and "scale" in out

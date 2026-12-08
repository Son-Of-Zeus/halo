from weditor.filters import keep_trace


def base():
    return {"hint": False, "reward": 1.0, "replay_ok": True, "turns": [], "env_log": [
        {"name": "describe_network"}, {"name": "run_target"}, {"name": "write_weights"}, {"name": "submit"}
    ]}


def test_keep_valid():
    ok, reasons = keep_trace(base())
    assert ok and reasons == []


def test_drop_early_edit():
    r = base(); r["env_log"] = [{"name": "write_weights"}, {"name": "describe_network"}, {"name": "run_target"}]
    ok, reasons = keep_trace(r)
    assert not ok and "edit_before_read_and_probe" in reasons


def test_drop_hint_word():
    r = base(); r["turns"] = [{"content": "", "reasoning": "The hint says x"}]
    ok, reasons = keep_trace(r)
    assert not ok and "hint_text" in reasons


def test_drop_low_reward():
    r = base(); r["reward"] = 0.8
    ok, reasons = keep_trace(r)
    assert not ok and "low_reward" in reasons


def test_drop_replay():
    r = base(); r["replay_ok"] = False
    ok, reasons = keep_trace(r)
    assert not ok and "replay_failed" in reasons


def test_drop_hinted():
    r = base(); r["hint"] = True
    ok, reasons = keep_trace(r)
    assert not ok and "hinted_episode" in reasons


def test_hint_regex_allows_ordinary_english():
    for text in ["The activation stats give hints", "saturation of unit 10 is a hint specifically for unit 10"]:
        r = base(); r["turns"] = [{"content": "", "reasoning": text}]
        ok, reasons = keep_trace(r)
        assert ok, (text, reasons)


def test_hint_regex_drops_private_or_reported_hint():
    for text in ["the hint says unit 3", "per the private hint"]:
        r = base(); r["turns"] = [{"content": "", "reasoning": text}]
        ok, reasons = keep_trace(r)
        assert not ok and "hint_text" in reasons


def test_drop_truncated_turn():
    r = base(); r["turns"] = [{"content": "", "reasoning": "", "truncated": True}]
    ok, reasons = keep_trace(r)
    assert not ok and "truncated_turn" in reasons


def test_drop_over_student_turn_token_limit():
    r = base(); r["turns"] = [{"content": "", "reasoning": "", "usage": {"completion_tokens": 4097}}]
    ok, reasons = keep_trace(r)
    assert not ok and "student_turn_limit" in reasons

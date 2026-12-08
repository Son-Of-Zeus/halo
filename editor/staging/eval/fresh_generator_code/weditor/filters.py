import re

from weditor.models import STUDENT_MAX_OUTPUT_TOKENS

READ_CALLS = {"describe_network", "weight_stats", "read_weights"}
PROBE_CALLS = {"run_target", "run_episodes"}
EDIT_CALLS = {"write_weights", "transform_units", "permute_units", "add_units"}


def keep_trace(trace):
    reasons = []
    names = [row.get("name") for row in trace.get("env_log", [])]
    first_edit = next((i for i, n in enumerate(names) if n in EDIT_CALLS), None)
    first_read = next((i for i, n in enumerate(names) if n in READ_CALLS), None)
    first_probe = next((i for i, n in enumerate(names) if n in PROBE_CALLS), None)
    if first_edit is not None and (first_read is None or first_probe is None or first_edit < first_read or first_edit < first_probe):
        reasons.append("edit_before_read_and_probe")
    text = "\n".join((t.get("content") or "") + "\n" + (t.get("reasoning") or "") for t in trace.get("turns", []))
    if re.search(r"\b(the|my|this|private|given|provided)\s+hint\b|\bhint\s+(says|said|states|tells|told|mentions|indicates)\b", text, re.I):
        reasons.append("hint_text")
    if float(trace.get("reward", 0.0) or 0.0) < 0.9:
        reasons.append("low_reward")
    if any(t.get("truncated") or t.get("finish_reason") == "length" or int((t.get("usage") or {}).get("completion_tokens", 0) or 0) >= STUDENT_MAX_OUTPUT_TOKENS for t in trace.get("turns", [])):
        reasons.append("truncated_turn")
    if any(int((t.get("usage") or {}).get("completion_tokens", 0) or 0) > STUDENT_MAX_OUTPUT_TOKENS for t in trace.get("turns", [])):
        reasons.append("student_turn_limit")
    if not trace.get("replay_ok"):
        reasons.append("replay_failed")
    if trace.get("context_events"):
        # Live truncation changed older tool outputs after early turns had already seen them,
        # so the stored row would not show what those turns saw. Same rule as the old over-28k rows: drop.
        reasons.append("context_truncated_in_episode")
    if trace.get("hint"):
        reasons.append("hinted_episode")
    return not reasons, reasons

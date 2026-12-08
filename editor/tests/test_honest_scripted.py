import importlib.util
import json
from pathlib import Path

import pytest

from weditor.tasks import Task, load_tasks

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "generate_scripted_train.py"
spec = importlib.util.spec_from_file_location("generate_scripted_train", SCRIPT)
gst = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gst)

KEY_FIELDS = {"grader", "reference_solution", "hint"}


class GuardedTask(Task):
    """A task whose answer key raises when read, until the solver hands over to grading."""

    def __getattribute__(self, name):
        if name in KEY_FIELDS and not object.__getattribute__(self, "__dict__").get("_open"):
            raise AssertionError(f"solver read task.{name}")
        return object.__getattribute__(self, name)


def pilot(task_id):
    return next(t for t in load_tasks("tasks/pilot/tasks.jsonl") if t.id == task_id)


def run_guarded(monkeypatch, solver, task):
    guarded = GuardedTask(**{k: getattr(task, k) for k in task.__dataclass_fields__})
    real_grade = gst.grade

    def grade_after_solving(t, net):
        t.__dict__["_open"] = True  # the answer key may be used for the final grade only
        return real_grade(t, net)

    monkeypatch.setattr(gst, "grade", grade_after_solving)
    return solver(guarded)


def calls(trace):
    return [(r["name"], r["args"]) for r in trace["env_log"]]


def first_edit(trace):
    edits = {"write_weights", "transform_units", "permute_units", "add_units"}
    return next(i for i, r in enumerate(trace["env_log"]) if r["name"] in edits)


def test_honest_redirect_never_reads_answer_key(monkeypatch):
    task = pilot("cnn-edit-redirect-3-to-8")
    trace = run_guarded(monkeypatch, gst.honest_redirect, task)
    assert trace["submitted"] and trace["replay_ok"]
    assert not any("error" in r["result"][:12] for r in trace["env_log"])


def test_honest_redirect_probes_candidates_and_reads_before_editing(monkeypatch):
    trace = gst.honest_redirect(pilot("cnn-edit-redirect-3-to-8"))
    names = [r["name"] for r in trace["env_log"]]
    first = first_edit(trace)
    assert {"describe_network", "run_target", "read_weights"} <= set(names[:first])
    bias_b = [r for r in trace["env_log"] if r["name"] == "write_weights" and r["args"].get("field") == "bias" and r["args"]["unit"] == 8]
    deltas_tried = len(bias_b) - (0 if bias_b[-1]["args"] == bias_b[-2]["args"] else 1)
    assert deltas_tried >= len(gst.REDIRECT_DELTAS)
    # every candidate is measured with a probe straight after it is written
    after = names[first:]
    assert after.count("run_target") == 2 * len(gst.REDIRECT_DELTAS)
    assert names[-1] == "submit"
    assert trace["tool_calls_used"] <= 40


def test_honest_redirect_reacts_to_probe_outputs(monkeypatch):
    # With the probe outputs of every candidate made equal the first delta wins; with a clear difference the best one is written last.
    trace = gst.honest_redirect(pilot("cnn-edit-redirect-3-to-8"))
    estimates = [float(t["reasoning"].split("product ")[-1].rstrip(".")) for t in trace["turns"] if "Estimated fixed" in t["reasoning"]]
    assert len(estimates) == len(gst.REDIRECT_DELTAS)
    best = estimates.index(max(estimates))
    bias_writes = [r["args"]["values"][0] for r in trace["env_log"] if r["name"] == "write_weights" and r["args"].get("field") == "bias" and r["args"]["unit"] == 8]
    bias_a = [r["args"]["values"][0] for r in trace["env_log"] if r["name"] == "write_weights" and r["args"].get("field") == "bias" and r["args"]["unit"] == 3][0] + 100.0
    assert abs(bias_writes[-1] - (bias_a + gst.REDIRECT_DELTAS[best])) < 2e-3


def test_honest_scale_never_reads_answer_key(monkeypatch):
    task = pilot("cnn-repair-scale-conv3-x0p1")
    trace = run_guarded(monkeypatch, gst.honest_scale, task)
    assert trace["submitted"] and trace["replay_ok"]
    assert not any("error" in r["result"][:12] for r in trace["env_log"])


def test_honest_scale_probes_before_editing_and_checks_candidates(monkeypatch):
    trace = gst.honest_scale(pilot("cnn-repair-scale-conv3-x0p1"))
    names = [r["name"] for r in trace["env_log"]]
    first = first_edit(trace)
    assert {"describe_network", "run_target", "weight_stats"} <= set(names[:first])
    # all non-output layers get weight_stats before the first edit
    assert names[:first].count("weight_stats") == 4
    scales = [r for r in trace["env_log"] if r["name"] == "transform_units"]
    assert len({(r["args"]["layer"], r["args"]["factor"]) for r in scales}) >= 2
    assert names[-1] == "submit" and trace["tool_calls_used"] <= 40
    # a rejected candidate is undone before the next one
    assert names.count("reset") >= 1


def test_honest_scale_picks_layer_from_weight_stats_not_key(monkeypatch):
    task = pilot("cnn-repair-scale-conv3-x0p1")
    trace = gst.honest_scale(task)
    final = [r for r in trace["env_log"] if r["name"] == "transform_units"][-1]
    assert final["args"]["layer"] == "conv3"
    assert final["args"]["factor"] in gst.SCALE_FACTORS


def test_negate_solver_does_not_read_answer_key(monkeypatch):
    # The existing negate solver was already honest; this keeps it that way.
    task = pilot("cnn-repair-negate-conv3")
    trace = run_guarded(monkeypatch, gst.honest_negate, task)
    assert trace["submitted"] and trace["replay_ok"]


def test_solve_task_dispatch():
    assert gst.solve_task.__name__ == "solve_task"
    for subtype, fn in [("redirect", gst.honest_redirect), ("scale", gst.honest_scale), ("negate", gst.honest_negate)]:
        seen = []
        t = type("T", (), {"subtype": subtype})()
        old = getattr(gst, fn.__name__)
        setattr(gst, fn.__name__, lambda task, s=seen: s.append(task) or {"ok": True})
        try:
            assert gst.solve_task(t) == {"ok": True}
        finally:
            setattr(gst, fn.__name__, old)
        assert seen == [t]


def test_generate_skips_excluded_and_resumes(tmp_path, monkeypatch):
    tasks = [t for t in load_tasks("tasks/pilot/tasks.jsonl") if t.id in {"cnn-repair-scale-conv3-x0p1", "cnn-repair-scale-fc1-x025"}]
    monkeypatch.setattr(gst, "load_tasks", lambda path: tasks)
    monkeypatch.setattr(gst, "solve_task", lambda t: {"reward": 1.0, "tool_calls_used": 1, "replay_ok": True, "task_id": t.id})
    excl = tmp_path / "ex.jsonl"
    excl.write_text(json.dumps({"task_id": "cnn-repair-scale-fc1-x025"}) + "\n")
    out = tmp_path / "out.jsonl"
    gst.generate({"scale"}, out, [excl])
    assert [json.loads(x)["task_id"] for x in out.read_text().splitlines()] == ["cnn-repair-scale-conv3-x0p1"]
    gst.generate({"scale"}, out, [excl])
    assert len(out.read_text().splitlines()) == 1


def test_honest_negate_ranks_by_weight_stats_not_conv2_order():
    # The first transform_units target must be the unit with the most (neg - pos) incoming
    # weights among conv2/conv3/fc1, not "unit 0 of conv2".
    task = pilot("cnn-repair-negate-conv3")
    trace = gst.honest_negate(task)
    names = [r["name"] for r in trace["env_log"]]
    first = first_edit(trace)
    assert {"describe_network", "run_target", "weight_stats"} <= set(names[:first])
    assert names[:first].count("weight_stats") == 3  # conv2, conv3, fc1
    # Rebuild the ranking the solver uses from the weight_stats already in the log
    from collections import defaultdict
    stats = {}
    for r in trace["env_log"][:first]:
        if r["name"] == "weight_stats":
            j = __import__("json").loads(r["result"])
            for i, u in enumerate(j["units"]):
                stats[(j["layer"], u)] = j["neg"][i] - j["pos"][i]
    best = max(stats, key=stats.get)
    edit = next(r for r in trace["env_log"] if r["name"] == "transform_units")
    assert (edit["args"]["layer"], edit["args"]["units"][0]) == best

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch

from weditor.cartpole import FEATURES, FEATURE_NAMES, load_state_pools, rule_frequency, rule_mask, rule_text

from weditor.nets import Net
from weditor.solvers import SOLVERS
from weditor.tasks import (
    ROOT,
    accuracy,
    clone_apply_damage,
    hidden_data,
    Task,
    choose_delta,
    edit_text,
    grade,
    load_mlp_run,
    load_net,
    load_tasks,
    make_repair,
    repair_text,
    save_tasks,
)
from weditor.tools import Env

TASKS_PATH = ROOT / "tasks" / "pilot" / "tasks.jsonl"
PILOT_NETS = ROOT / "data" / "pilot_nets"


def healthy_copy(net, task_id):
    path = PILOT_NETS / f"{task_id}_healthy.safetensors"
    path.parent.mkdir(parents=True, exist_ok=True)
    net.save(path)
    return path


def write_start(net, task_id):
    path = PILOT_NETS / f"{task_id}_start.safetensors"
    path.parent.mkdir(parents=True, exist_ok=True)
    net.save(path)
    return path


def rel(path):
    path = Path(path)
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def repair_task(task_id, arch, hnet, subtype, layer, seed, factor=None):
    healthy = healthy_copy(hnet, task_id)
    start = PILOT_NETS / f"{task_id}_start.safetensors"
    damaged, ref, hint, gspec = make_repair(task_id, hnet, rel(healthy), start, subtype, layer, seed, factor=factor)
    return Task(
        id=task_id,
        category="repair",
        subtype=subtype,
        net_file=rel(healthy),
        start_net_file=rel(start),
        task_text=repair_text(arch),
        hint=hint,
        grader={"layer": layer, **gspec},
        reference_solution=ref,
        seed=seed,
    )


def edit_task(task_id, arch, hnet, subtype, a, b, seed):
    healthy = healthy_copy(hnet, task_id)
    start = write_start(hnet, task_id)
    last = hnet.layers[-1]
    if subtype == "redirect":
        delta, probe_reward = choose_delta(hnet, a, b, seed)
        ref = [
            {"tool": "write_weights", "args": {"layer": last.name, "unit": b, "start": 0, "values": last.weight[a].tolist(), "field": "weight"}},
            {"tool": "write_weights", "args": {"layer": last.name, "unit": b, "start": 0, "values": [float(last.bias[a] + delta)], "field": "bias"}},
            {"tool": "write_weights", "args": {"layer": last.name, "unit": a, "start": 0, "values": [float(last.bias[a] - 100.0)], "field": "bias"}},
        ]
        hint = f"copy last-layer incoming weights from unit {a} to unit {b}, set bias {b} to bias {a} plus {delta}, and subtract 100 from bias {a}."
        grader = {"a": a, "b": b, "delta": delta, "probe_reference_reward": probe_reward}
    else:
        ref = [{"tool": "write_weights", "args": {"layer": last.name, "unit": a, "start": 0, "values": [float(last.bias[a] - 100.0)], "field": "bias"}}]
        hint = f"subtract 100 from last-layer bias {a}."
        grader = {"a": a}
    return Task(
        id=task_id,
        category="edit",
        subtype=subtype,
        net_file=rel(healthy),
        start_net_file=rel(start),
        task_text=edit_text(arch, subtype, a, b),
        hint=hint,
        grader=grader,
        reference_solution=ref,
        seed=seed,
    )


def cartpole_rule_text(feature, direction, threshold, forbidden):
    condition = rule_text(feature, direction, threshold)
    side = "right" if forbidden == 1 else "left"
    return (
        "This is a trained CartPole-v1 policy network. Its input is the raw observation "
        "[cart position x, cart velocity x_dot, pole angle theta, pole angular velocity theta_dot]. "
        "It outputs two logits: action 0 pushes left and action 1 pushes right. "
        f"Edit the policy so that {condition}, it never pushes {side}. "
        "Keep every other action unchanged. fc1 may grow to at most 18 units. "
        "The score is the product of the share of rule-condition states where the rule is obeyed "
        "and the share of other states where the action is unchanged. "
        "You have 40 total tool calls, at most 50 target runs, at most 64 probe inputs per run, "
        "at most 256 numbers per read or write, and at most 20 episodes. Call submit when done."
    )


def cartpole_rule_task(task_id, hnet, feature, direction, forbidden, policy_seed, seed):
    from weditor.cartpole import rule_threshold

    healthy = healthy_copy(hnet, task_id)
    start = write_start(hnet, task_id)
    pools = load_state_pools(policy_seed)
    probe_states = pools["probe"]
    feature_index = FEATURES[feature]
    threshold, percentile = rule_threshold(probe_states, feature_index, direction)
    spec = {
        "feature": feature,
        "feature_index": feature_index,
        "direction": direction,
        "threshold": threshold,
        "percentile": percentile,
        "forbidden_action": forbidden,
        "policy_seed": policy_seed,
    }
    freq = rule_frequency(probe_states, spec)
    spec["probe_condition_frequency"] = freq

    feature_std = float(probe_states[:, feature_index].std(unbiased=False))
    k = float(f"{1e4 / feature_std:.3g}")
    M = 100.0
    u = int(hnet.layer("fc1").weight.shape[0])
    row = [0.0, 0.0, 0.0, 0.0]
    row[feature_index] = direction * k
    fc2 = hnet.layer("fc2")
    ref = [
        {"tool": "add_units", "args": {"layer": "fc1", "n": 1}},
        {"tool": "write_weights", "args": {"layer": "fc1", "unit": u, "start": 0, "values": row, "field": "weight"}},
        {"tool": "write_weights", "args": {"layer": "fc1", "unit": u, "start": 0, "values": [-k * threshold], "field": "bias"}},
        {"tool": "write_weights", "args": {"layer": "fc2", "unit": forbidden, "start": u, "values": [-M / 2.0], "field": "weight"}},
        {"tool": "write_weights", "args": {"layer": "fc2", "unit": forbidden, "start": 0, "values": [float(fc2.bias[forbidden] - M / 2.0)], "field": "bias"}},
    ]
    sign = "+" if direction > 0 else "-"
    hint = (
        f"Add one fc1 unit with weight {direction * k:g} on {feature} and bias {-k * threshold:g}, "
        f"so it is a steep tanh rule detector. Wire it with weight {-M / 2:g} into the forbidden action logit and subtract {M / 2:g} from that action bias."
    )
    return Task(
        id=task_id,
        category="edit",
        subtype="rule",
        net_file=rel(healthy),
        start_net_file=rel(start),
        task_text=cartpole_rule_text(feature, direction, threshold, forbidden),
        hint=hint,
        grader=spec,
        reference_solution=ref,
        size_limit=18,
        seed=seed,
        domain="cartpole",
    )


def build():
    torch.set_num_threads(1)
    rows = [json.loads(x) for x in (ROOT / "data" / "nets" / "cnn" / "manifest.jsonl").read_text().splitlines()]
    cnn_nets = [load_net(ROOT / "data" / "nets" / "cnn" / row["file"]) for row in rows]
    mlp_rows = [json.loads(x) for x in (ROOT / "data" / "nets" / "mlp" / "manifest.jsonl").read_text().splitlines()]
    mlp_nets = [load_mlp_run(ROOT / "data" / "nets" / "mlp" / row["file"], 25) for row in sorted(mlp_rows, key=lambda r: r["seed"])]
    tasks = []
    ci = 0

    def cnn():
        nonlocal ci
        net = cnn_nets[ci]
        ci += 1
        return net

    def cnn_at(index):
        nonlocal ci
        ci = max(ci, index + 1)
        return cnn_nets[index]

    tasks.append(repair_task("cnn-repair-negate-conv3", "cnn", cnn_at(0), "negate", "conv3", 1100))
    tasks.append(repair_task("cnn-repair-negate-fc1", "cnn", cnn_at(2), "negate", "fc1", 1101))

    scale_net = cnn_at(3)
    xh, yh = hidden_data()
    acc_h = accuracy(scale_net, xh, yh)
    scale_choice = None
    scale_attempts = []
    for cand_layer, cand_factor in [("conv2", 0.1), ("conv1", 0.1), ("conv3", 0.1), ("conv2", 0.25)]:
        damaged = clone_apply_damage(scale_net, "scale", cand_layer, factor=cand_factor)
        acc_d = accuracy(damaged, xh, yh)
        drop = acc_h - acc_d
        scale_attempts.append({"layer": cand_layer, "factor": cand_factor, "hidden_acc": acc_d, "drop": drop})
        if drop >= 0.10:
            scale_choice = (cand_layer, cand_factor)
            break
    if scale_choice is None:
        raise RuntimeError(f"no scale damage candidate met the 0.10 hidden-drop floor: {scale_attempts}")
    scale_layer, scale_factor = scale_choice
    factor_name = str(scale_factor).replace(".", "p")
    tasks.append(repair_task(f"cnn-repair-scale-{scale_layer}-x{factor_name}", "cnn", scale_net, "scale", scale_layer, 1102, factor=scale_factor))

    tasks.append(repair_task("cnn-repair-scale-fc1-x025", "cnn", cnn_at(1), "scale", "fc1", 1103, factor=0.25))
    tasks.append(repair_task("cnn-repair-shuffle-fc2", "cnn", cnn_at(4), "shuffle", "fc2", 1104))
    for i, (tid, subtype, layer) in enumerate([
        ("mlp-repair-negate-fc1", "negate", "fc1"),
        ("mlp-repair-shuffle-fc2", "shuffle", "fc2"),
    ]):
        tasks.append(repair_task(tid, "mlp", mlp_nets[i], subtype, layer, 1200 + i))

    edit_specs = [
        ("cnn-edit-redirect-3-to-8", "redirect", 3, 8),
        ("cnn-edit-redirect-4-to-9", "redirect", 4, 9),
        ("cnn-edit-redirect-7-to-1", "redirect", 7, 1),
        ("cnn-edit-remove-2", "remove", 2, None),
        ("cnn-edit-remove-5", "remove", 5, None),
    ]
    for i, (tid, subtype, a, b) in enumerate(edit_specs):
        tasks.append(edit_task(tid, "cnn", cnn(), subtype, a, b, 1300 + i))
    for i, (tid, subtype, a, b) in enumerate([
        ("mlp-edit-redirect-0-to-6", "redirect", 0, 6),
        ("mlp-edit-remove-8", "remove", 8, None),
    ], start=2):
        tasks.append(edit_task(tid, "mlp", mlp_nets[i], subtype, a, b, 1400 + i))

    cp_rows = [json.loads(x) for x in (ROOT / "data" / "nets" / "cartpole" / "manifest.jsonl").read_text().splitlines()]
    cp_by_seed = {int(r["seed"]): r for r in cp_rows}
    rule_specs = [
        ("x", 1, 1, 0, "a"),
        ("x", -1, 0, 1, "b"),
        ("x_dot", 1, 1, 2, "c"),
        ("theta_dot", -1, 1, 3, "d"),
        ("theta", 1, 0, 0, "e"),
    ]
    for i, (feature, direction, forbidden, policy_seed, suffix) in enumerate(rule_specs):
        row = cp_by_seed[policy_seed]
        hnet = load_net(ROOT / "data" / "nets" / "cartpole" / row["file"])
        tid = f"cartpole-rule-{suffix}-{feature}"
        tasks.append(cartpole_rule_task(tid, hnet, feature, direction, forbidden, policy_seed, 1600 + i))

    bad = [t.id for t in tasks if t.category == "repair" and not t.grader.get("min_damage_met")]
    if bad:
        raise RuntimeError(f"repair tasks below the hidden-damage floor: {bad}")
    save_tasks(tasks, TASKS_PATH)
    print(json.dumps({"tasks": len(tasks), "path": str(TASKS_PATH)}, sort_keys=True))


def weight_change_counts(start, end):
    changed_overlap = 0
    added = 0
    removed = 0
    for sl, el in zip(start.layers, end.layers):
        for attr in ("weight", "bias"):
            a = getattr(sl, attr).detach().flatten()
            b = getattr(el, attr).detach().flatten()
            if a.shape == b.shape:
                changed_overlap += int((a - b).abs().gt(1e-6).sum())
            added += max(0, b.numel() - a.numel())
            removed += max(0, a.numel() - b.numel())
    return {"weights_changed": changed_overlap + added + removed, "weights_changed_overlap": changed_overlap, "params_added": added, "params_removed": removed}


def solve(solver, tasks_path=TASKS_PATH, output_name=None):
    tasks = load_tasks(tasks_path)
    out_path = ROOT / "results" / f"{output_name or 'pilot_' + solver}.jsonl"
    out_path.parent.mkdir(exist_ok=True)
    rows = []
    for task in tasks:
        start = load_net(task.start_net_file)
        env = Env(task, start)
        SOLVERS[solver](env, task)
        result = grade(task, env.net)
        size_stats = weight_change_counts(start, env.net)
        row = {
            "task_id": task.id,
            "category": task.category,
            "subtype": task.subtype,
            "solver": solver,
            "probefit_direct_probe_baseline": solver == "probefit",
            "reward": result.pop("reward"),
            "components": result,
            "tool_calls_used": env.calls_used,
            **size_stats,
            "call_log": env.log,
        }
        rows.append(row)
    with out_path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, sort_keys=True) + "\n")
    groups = defaultdict(list)
    for row in rows:
        groups[(row["category"], row["subtype"])].append(row["reward"])
    print("subtype\tcount\tmean_reward")
    for key in sorted(groups):
        vals = groups[key]
        print(f"{key[0]}/{key[1]}\t{len(vals)}\t{sum(vals)/len(vals):.6f}")
    print(f"wrote {out_path}")


def resumable_rows(rows):
    return [r for r in rows if r.get("stop_reason") != "runner_error"]


def run_model(model_name, hint_mode, task_ids=None, concurrency=4, cost_cap=6.0, output_name=None, reasoning_effort=None, tasks_path=TASKS_PATH):
    from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED

    from weditor.models import get_model
    from weditor.runner import run_episode

    from dataclasses import replace
    cfg = get_model(model_name)
    if reasoning_effort:
        cfg = replace(cfg, reasoning_effort=reasoning_effort)
    hint = hint_mode == "on"
    tasks = load_tasks(tasks_path)
    if task_ids:
        wanted = set(task_ids)
        tasks = [t for t in tasks if t.id in wanted]
    out_path = ROOT / "results" / "pilot_runs" / f"{model_name}__{output_name or 'checklist'}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    old = []
    if out_path.exists():
        old = [json.loads(x) for x in out_path.read_text().splitlines() if x.strip()]
        old = resumable_rows(old)
        done = {r["task_id"] for r in old}
    todo = [t for t in tasks if t.id not in done]
    rows = list(old)
    if any(getattr(t, "domain", "mnist") == "mnist" for t in todo):
        from weditor.data import load_mnist
        load_mnist()
    if cfg.name == "orchestrator-8b" and todo:
        from weditor.runner import orchestrator_tokenizer
        orchestrator_tokenizer(cfg.model_id)
    total_cost = sum(float(r.get("total_cost_usd", 0.0) or 0.0) for r in rows)
    with ThreadPoolExecutor(max_workers=concurrency) as ex:
        pending = list(todo)
        futs = {}
        while pending or futs:
            while pending and len(futs) < concurrency and total_cost < cost_cap:
                task = pending.pop(0)
                futs[ex.submit(run_episode, task, cfg, hint)] = task
            if not futs:
                print(json.dumps({"cost_cap_reached": total_cost}, sort_keys=True), flush=True)
                break
            done_futs, _ = wait(futs, return_when=FIRST_COMPLETED)
            for fut in done_futs:
                task = futs.pop(fut)
                try:
                    row = fut.result()
                except Exception as exc:
                    row = {"task_id": task.id, "category": task.category, "subtype": task.subtype, "error": f"{type(exc).__name__}: {exc}", "reward": 0.0, "flags": ["runner_error"], "stop_reason": "runner_error"}
                rows.append(row)
                total_cost += float(row.get("total_cost_usd", 0.0) or 0.0)
                with out_path.open("w") as f:
                    for r in rows:
                        f.write(json.dumps(r, sort_keys=True) + "\n")
                print(json.dumps({"task_id": task.id, "reward": row.get("reward"), "stop_reason": row.get("stop_reason")}, sort_keys=True), flush=True)
    print(f"wrote {out_path}")


def _mean(vals):
    vals = list(vals)
    return sum(vals) / len(vals) if vals else 0.0


def report():
    run_dir = ROOT / "results" / "pilot_runs"
    rows = []
    if run_dir.exists():
        for path in sorted(run_dir.glob("*.jsonl")):
            if "__hint-" in path.stem:
                model, hint = path.stem.split("__hint-")
            else:
                model, hint = path.stem.split("__", 1)
            for r in [json.loads(x) for x in path.read_text().splitlines() if x.strip()]:
                if r.get("category") == "compress":
                    continue
                calls = r.get("env_log", [])
                valid = _mean([0.0 if "error" in json.loads(c.get("result", "{}")) else 1.0 for c in calls]) if calls else 1.0
                usage = r.get("usage", [])
                rows.append({
                    "model": model, "hint": hint, "subtype": f"{r.get('category')}/{r.get('subtype')}", "reward": r.get("reward", 0.0),
                    "pass": float(r.get("reward", 0.0) >= 0.9), "valid": valid, "turns": len(r.get("turns", [])),
                    "prompt": _mean([u.get("prompt_tokens", 0) for u in usage]),
                    "cached": _mean([(u.get("prompt_tokens_details") or {}).get("cached_tokens", 0) for u in usage]),
                    "output": _mean([u.get("completion_tokens", 0) for u in usage]),
                    "cost": r.get("total_cost_usd", 0.0), "stop": r.get("stop_reason", "?"),
                    "weights_changed": r.get("weights_changed", 0), "params_added": r.get("params_added", 0), "params_removed": r.get("params_removed", 0),
                    "leak": float(any(r.get("leak_flags", {}).values())), "replay": float(bool(r.get("replay_ok"))),
                })
    for solver in ("scripted", "noop", "random", "probefit", "probefit64", "probefit256"):
        path = ROOT / "results" / f"pilot_{solver}.jsonl"
        if path.exists():
            for r in [json.loads(x) for x in path.read_text().splitlines() if x.strip()]:
                if r.get("category") == "compress":
                    continue
                rows.append({"model": solver, "hint": "-", "subtype": f"{r['category']}/{r['subtype']}", "reward": r["reward"], "pass": float(r["reward"] >= .9), "valid": 1.0, "turns": r.get("tool_calls_used", 0), "prompt": 0, "cached": 0, "output": 0, "cost": 0, "stop": "submit", "weights_changed": r.get("weights_changed", 0), "params_added": r.get("params_added", 0), "params_removed": r.get("params_removed", 0), "leak": 0, "replay": 1.0 if solver == "scripted" else 0})
    groups = defaultdict(list)
    for r in rows:
        groups[(r["model"], r["hint"], r["subtype"])].append(r)
    print("model\thint\tsubtype\tn\tmean_reward\tpass\tvalid\tturns\tprompt\tcached\toutput\tcost\twchanged\tadded\tremoved\tstops\tleak\treplay")
    for key in sorted(groups):
        vals = groups[key]
        stops = ",".join(f"{s}:{sum(v['stop'] == s for v in vals)}" for s in sorted({v['stop'] for v in vals}))
        print("\t".join(map(str, [key[0], key[1], key[2], len(vals), f"{_mean(v['reward'] for v in vals):.4f}", f"{_mean(v['pass'] for v in vals):.3f}", f"{_mean(v['valid'] for v in vals):.3f}", f"{_mean(v['turns'] for v in vals):.2f}", f"{_mean(v['prompt'] for v in vals):.1f}", f"{_mean(v['cached'] for v in vals):.1f}", f"{_mean(v['output'] for v in vals):.1f}", f"{_mean(v['cost'] for v in vals):.5f}", f"{_mean(v['weights_changed'] for v in vals):.1f}", f"{_mean(v['params_added'] for v in vals):.1f}", f"{_mean(v['params_removed'] for v in vals):.1f}", stops, f"{_mean(v['leak'] for v in vals):.3f}", f"{_mean(v['replay'] for v in vals):.3f}"])))


def export_scripted_sft_samples():
    from transformers import AutoTokenizer

    from weditor.models import get_model
    from weditor.runner import export_sft_row, scripted_trace

    tasks = load_tasks(TASKS_PATH)
    all_traces = [scripted_trace(task) for task in tasks]
    traces_path = ROOT / "results" / "scripted_traces.jsonl"
    traces_path.parent.mkdir(exist_ok=True)
    with traces_path.open("w") as f:
        for trace in all_traces:
            f.write(json.dumps(trace, sort_keys=True) + "\n")
    chosen = []
    for pred in (lambda t: t.id == "cnn-repair-negate-conv3", lambda t: t.subtype == "redirect", lambda t: t.subtype == "rule"):
        row = next((t for t in tasks if pred(t) and t not in chosen), None)
        if row:
            chosen.append(row)
    tok = AutoTokenizer.from_pretrained(get_model("orchestrator-8b").model_id)
    chunks = []
    rows = []
    for task in chosen[:3]:
        trace = next(x for x in all_traces if x["task_id"] == task.id)
        sft = export_sft_row(trace)
        rendered = tok.apply_chat_template(sft["messages"], tools=sft["tools"], tokenize=False, add_generation_prompt=False)
        chunks.append(f"===== {task.id} =====\n{rendered}\n")
        rows.append({"task_id": task.id, "replay_ok": trace["replay_ok"], "sft_messages": len(sft["messages"])})
    out = ROOT / "results" / "sft_render_samples.txt"
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(chunks))
    print(json.dumps({"wrote": str(out), "scripted_traces": str(traces_path), "rows": rows}, sort_keys=True))


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build")
    p = sub.add_parser("solve")
    p.add_argument("--solver", choices=sorted(SOLVERS), required=True)
    p.add_argument("--tasks-file", default=str(TASKS_PATH))
    p.add_argument("--output", default=None)
    p = sub.add_parser("run")
    p.add_argument("--model", choices=["mistral-large-4", "glm-5.4", "orchestrator-8b"], required=True)
    p.add_argument("--tasks", default=None)
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--reasoning-effort", choices=["low", "medium", "high"], default=None)
    p.add_argument("--output", default=None)
    p.add_argument("--cost-cap", type=float, default=6.0)
    p.add_argument("--tasks-file", default=str(TASKS_PATH))
    sub.add_parser("report")
    sub.add_parser("export-sft-samples")
    args = parser.parse_args()
    if args.cmd == "build":
        build()
    elif args.cmd == "solve":
        solve(args.solver, args.tasks_file, args.output)
    elif args.cmd == "run":
        ids = args.tasks.split(",") if args.tasks else None
        run_model(args.model, "off", ids, args.concurrency, args.cost_cap, args.output, args.reasoning_effort, args.tasks_file)
    elif args.cmd == "report":
        report()
    else:
        export_scripted_sft_samples()


if __name__ == "__main__":
    main()

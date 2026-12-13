"""Evaluate an OpenAI-compatible vLLM endpoint on the wsp_py eval splits.

    python -m editor.wsp_py.eval_runner --output-dir results/base --splits all --mode noreason

Talks to ``/v1/chat/completions`` with the two-tool schema (``run_python`` + ``submit``) using only the
standard library for HTTP (no httpx/requests/openai needed on the GPU box). Lessons carried over from
``editor/weditor/runner.py``:

* reasoning is read from either ``reasoning_content`` or ``reasoning`` (vLLM versions differ), and in
  ``reason`` mode it is sent back in history as ``reasoning_content`` (what the SFT rows were rendered with);
  ``--send-reasoning 0|1`` overrides that independently of the thinking switch (weditor's
  WEDITOR_SEND_REASONING),
* ``finish_reason == length`` is a truncation: nudge once, stop after 3 in a row (``truncation``),
* a reply with no tool call gets the nudge "Call a tool, or call submit."; 3 in a row -> ``no_tool_calls``,
* malformed / unknown tool calls never crash the episode: the model gets a clean error tool message,
* a context guard (estimate before the call, real ``usage`` after, plus vLLM's HTTP 400 context error) ends the
  episode as ``context_overflow`` and grades the model as it stands; ``max_turns`` does the same,
* transient HTTP errors (429/5xx/connection) are retried with back-off; other 4xx are not,
* optional ``--repetition-penalty``.

Each episode runs in a worker PROCESS (``--concurrency``): the sandbox uses SIGALRM and redirects the
process-wide stdout, neither of which is safe in threads, and model-written code can then never take down
the runner. No secrets are read or written (an optional bearer token may be given via $VLLM_API_KEY and is
never logged).
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import multiprocessing as mp
import os
import statistics
import sys
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
SPLIT_FILES = {"test": "eval_test.jsonl", "hard": "eval_hard.jsonl", "transfer": "eval_transfer.jsonl",
               "modelzoo": "eval_modelzoo.jsonl"}
ALL_SPLITS = ["test", "hard", "transfer"]  # what `--splits all` means; "modelzoo" (real ModelZoo MNIST CNNs) is opt-in
SOLVED_AT = 0.95
NUDGE = "Call a tool, or call submit."
TRUNC_NUDGE = "Your last reply was cut off at the output limit. Reply now with a short plan and one tool call."
DEFAULT_MODEL = "nvidia/Nemotron-Orchestrator-8B"
CONTEXT_WINDOW = 40960  # --max-model-len used by the weditor vLLM launchers


# ----------------------------------------------------------------------------- HTTP (stdlib only)
class ApiError(Exception):
    def __init__(self, status: int | None, body: str):
        super().__init__(f"HTTP {status}: {body[:500]}")
        self.status = status
        self.body = body


def is_context_error(err: ApiError) -> bool:
    b = (err.body or "").lower()
    return err.status == 400 and ("context length" in b or "context_length" in b or "maximum context" in b
                                  or "too many tokens" in b or "prompt is too long" in b)


def post_chat(base_url: str, payload: dict, timeout: float, retries: int, base_delay: float) -> dict:
    """POST to <base_url>/chat/completions; retry 429/5xx/connection errors, raise ApiError otherwise."""
    url = base_url.rstrip("/") + "/chat/completions"
    headers = {"Content-Type": "application/json"}
    key = os.environ.get("VLLM_API_KEY")
    if key:
        headers["Authorization"] = "Bearer " + key
    data = json.dumps(payload).encode()
    last: Exception | None = None
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(url, data=data, headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode())
        except urllib.error.HTTPError as exc:
            body = exc.read().decode(errors="replace")
            err = ApiError(exc.code, body)
            if exc.code == 429 or exc.code >= 500:
                last = err
            else:
                raise err
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError, json.JSONDecodeError) as exc:
            last = ApiError(None, f"{type(exc).__name__}: {exc}")
        if attempt < retries:
            time.sleep(min(30.0, base_delay * (2 ** attempt)))
    raise last if last else ApiError(None, "unknown")


# ----------------------------------------------------------------------------- helpers
def estimate_tokens(messages: list[dict], tools: list[dict]) -> int:
    """Conservative (over-)estimate with no tokenizer: ~3 chars per token for JSON/code-heavy text."""
    return int(len(json.dumps(messages) + json.dumps(tools)) / 3.0) + 64


def parse_assistant(data: dict) -> dict:
    choice = data["choices"][0]
    msg = choice.get("message") or {}
    content = msg.get("content")
    if isinstance(content, list):  # some servers return content parts
        content = "".join(str(p.get("text", "")) for p in content if isinstance(p, dict))
    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
    calls = []
    for i, call in enumerate(msg.get("tool_calls") or []):
        fn = call.get("function") or {}
        raw = fn.get("arguments", "")
        calls.append({"id": call.get("id") or f"call_{i}", "name": fn.get("name", ""), "raw_arguments": raw})
    return {"content": content or "", "reasoning": reasoning, "tool_calls": calls,
            "usage": data.get("usage") or {}, "finish_reason": choice.get("finish_reason")}


def parse_tool_args(raw: Any) -> tuple[dict | None, str | None]:
    """-> (args, error). A dict is accepted as-is; a string must be a JSON object."""
    if isinstance(raw, dict):
        return raw, None
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return {}, None
    try:
        val = json.loads(raw)
    except Exception as exc:  # noqa: BLE001
        return None, f"tool arguments were not valid JSON ({type(exc).__name__}: {exc}). Send a JSON object."
    if not isinstance(val, dict):
        return None, "tool arguments must be a JSON object."
    return val, None


def execute_call(ep, name: str, args: dict) -> tuple[str, bool, bool, bool]:
    """-> (tool_message, done, is_tool_error, is_python_error)."""
    if name == "run_python":
        code = args.get("code")
        if not isinstance(code, str):
            return "Error: run_python needs a string argument 'code'.", False, True, False
        out = ep.run_python(code)
        return out, False, False, "[stderr]" in out
    if name == "submit":
        allowed = {"answer", "refuse", "reason"}
        extra = sorted(set(args) - allowed)
        if extra:
            return f"Error: submit got unexpected argument(s) {extra}; allowed: answer, refuse, reason.", False, True, False
        answer, refuse, reason = args.get("answer", ""), args.get("refuse", False), args.get("reason", "")
        if not isinstance(answer, str) or not isinstance(reason, str) or not isinstance(refuse, bool):
            return "Error: submit needs answer:string, refuse:boolean, reason:string.", False, True, False
        try:
            return json.dumps(ep.submit(answer=answer, refuse=refuse, reason=reason)), True, False, False
        except Exception as exc:  # noqa: BLE001 - a grader error must not kill the run
            return f"Error: submit failed: {type(exc).__name__}: {exc}", False, True, False
    return f"Error: unknown tool '{name}'. Use run_python or submit.", False, True, False


def build_task(split: str, row: dict):
    from . import tasks as T
    from . import transfer_eval as TE

    if row["split"] == "modelzoo":
        from . import modelzoo_eval as MZ

        return MZ.make_modelzoo_task(row["family"], row["seed"])
    if row["split"] == "transfer":
        return TE.make_transfer_task(row["family"], row["seed"])
    return T.make_task(row["family"], row["seed"], row["split"])


# ----------------------------------------------------------------------------- one episode
def run_episode(job: dict) -> dict:
    """Run one (split, task, eval_seed) episode. Runs in a worker process (or inline if concurrency==1)."""
    import torch

    from .env import TOOL_SCHEMAS, Episode
    from .solver import SYSTEM

    cfg = job["cfg"]
    row = job["row"]
    split = job["split"]
    eval_seed = job["eval_seed"]
    started = time.time()
    torch.set_num_threads(int(cfg["build_threads"]))  # fixed => transfer CNNs rebuild identically
    base = {"split": split, "family": row["family"], "task_id": row["task_id"], "task_seed": row["seed"],
            "eval_seed": eval_seed, "subtype": row.get("subtype"), "model": cfg["model"], "mode": cfg["mode"]}
    try:
        if cfg.get("frozen_weights"):
            from .frozen import build_frozen_task

            task = build_frozen_task(split, row, cfg["frozen_weights"])
        else:
            task = build_task(split, row)
    except Exception as exc:  # noqa: BLE001
        return {**base, "reward": 0.0, "solved": False, "submitted": False, "stop_reason": "task_build_error",
                "error": f"{type(exc).__name__}: {exc}", "n_turns": 0, "wall_time_sec": time.time() - started}
    ep = Episode(task, timeout_s=cfg["python_timeout"])
    weight_hash = task.weight_hash()
    messages: list[dict] = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": row["prompt"]}]
    send_reasoning = cfg["send_reasoning"]
    limit = int(cfg["context_limit"]) - int(cfg["max_output_tokens"]) - int(cfg["context_margin"])
    turns: list[dict] = []
    stop = "max_turns"
    error = None
    no_tool_streak = trunc_streak = 0
    n_calls = n_tool_err = n_py = n_py_err = 0
    last_total = 0  # real prompt+completion tokens of the previous call (from usage)
    max_prompt = 0
    completion_total = 0

    for turn in range(int(cfg["max_turns"])):
        est = estimate_tokens(messages, TOOL_SCHEMAS)
        if est > limit or (last_total and last_total + 256 > limit):
            stop = "context_overflow"
            break
        payload: dict[str, Any] = {
            "model": cfg["model"], "messages": messages, "tools": TOOL_SCHEMAS, "tool_choice": "auto",
            "max_tokens": cfg["max_output_tokens"], "temperature": cfg["temperature"], "seed": eval_seed,
            "chat_template_kwargs": {"enable_thinking": cfg["mode"] == "reason"},
        }
        if cfg.get("top_p") is not None:
            payload["top_p"] = cfg["top_p"]
        if cfg.get("top_k") is not None:
            payload["top_k"] = cfg["top_k"]
        if cfg.get("repetition_penalty") not in (None, 1.0):
            payload["repetition_penalty"] = cfg["repetition_penalty"]
        try:
            data = post_chat(cfg["base_url"], payload, cfg["http_timeout"], cfg["retries"], cfg["retry_delay"])
            out = parse_assistant(data)
        except ApiError as exc:
            stop = "context_overflow" if is_context_error(exc) else "api_error"
            error = str(exc)
            turns.append({"turn": turn, "error": error})
            break
        except Exception as exc:  # noqa: BLE001 - e.g. a response with no choices
            stop, error = "api_error", f"bad response: {type(exc).__name__}: {exc}"
            turns.append({"turn": turn, "error": error})
            break
        usage = out["usage"]
        pt, ct = int(usage.get("prompt_tokens", 0) or 0), int(usage.get("completion_tokens", 0) or 0)
        max_prompt = max(max_prompt, pt)
        completion_total += ct
        last_total = pt + ct
        asst: dict[str, Any] = {"role": "assistant", "content": out["content"]}
        if send_reasoning and out["reasoning"].strip():
            asst["reasoning_content"] = out["reasoning"]
        if not out["content"] and not out["tool_calls"]:
            asst["content"] = "[empty response]"
        if out["tool_calls"]:
            asst["tool_calls"] = [{"id": c["id"], "type": "function",
                                   "function": {"name": c["name"],
                                                "arguments": c["raw_arguments"] if isinstance(c["raw_arguments"], str)
                                                else json.dumps(c["raw_arguments"])}} for c in out["tool_calls"]]
        messages.append(asst)
        truncated = out["finish_reason"] == "length"
        turns.append({"turn": turn, "content": out["content"], "reasoning": out["reasoning"],
                      "tool_calls": out["tool_calls"], "finish_reason": out["finish_reason"],
                      "prompt_tokens": pt, "completion_tokens": ct, "truncated": truncated})
        trunc_streak = trunc_streak + 1 if truncated else 0
        if trunc_streak >= 3:
            stop = "truncation"
            break
        if not out["tool_calls"]:
            if truncated:
                messages.append({"role": "user", "content": TRUNC_NUDGE})
                continue
            no_tool_streak += 1
            if no_tool_streak >= int(cfg["max_no_tool_streak"]):
                stop = "no_tool_calls"
                break
            messages.append({"role": "user", "content": NUDGE})
            continue
        no_tool_streak = 0
        done = False
        for c in out["tool_calls"]:
            n_calls += 1
            args, perr = parse_tool_args(c["raw_arguments"])
            if perr is not None:
                text, is_done, terr, pyerr = "Error: " + perr, False, True, False
            else:
                text, is_done, terr, pyerr = execute_call(ep, c["name"], args)
            n_tool_err += int(terr)
            if c["name"] == "run_python" and not terr:
                n_py += 1
                n_py_err += int(pyerr)
            messages.append({"role": "tool", "tool_call_id": c["id"], "name": c["name"], "content": text})
            if is_done:
                done = True
                break  # later calls in the same reply are ignored: the episode is over
        if done:
            stop = "submit"
            break
    else:
        stop = "max_turns"

    model_submitted = ep.submitted
    reward = 0.0
    if not model_submitted:  # max_turns / context_overflow / ...: grade the model exactly as it stands
        try:
            ep.submit()
        except Exception as exc:  # noqa: BLE001
            error = error or f"final grade failed: {type(exc).__name__}: {exc}"
    if ep.submitted:
        reward = float(ep.score)
    submitted = model_submitted
    return {**base, "reward": reward, "solved": reward >= SOLVED_AT, "submitted": submitted, "stop_reason": stop,
            "error": error, "n_turns": len(turns), "n_tool_calls": n_calls, "n_tool_errors": n_tool_err,
            "n_python_calls": n_py, "n_python_errors": n_py_err, "max_prompt_tokens": max_prompt,
            "completion_tokens_total": completion_total, "task_weight_hash": weight_hash,
            "send_reasoning": send_reasoning, "wall_time_sec": round(time.time() - started, 3),
            "turns": turns, "messages": messages}


# ----------------------------------------------------------------------------- orchestration
def load_rows(split: str, limit: int | None, data_dir: Path | None = None) -> list[dict]:
    path = (data_dir or DATA) / SPLIT_FILES[split]
    if not path.exists():
        how = ("python -m editor.wsp_py.modelzoo_eval build" if split == "modelzoo"
               else "python -m editor.wsp_py.build_dataset")
        raise SystemExit(f"missing {path}: build it with  {how}")
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    if limit:
        # round-robin across families so a small --limit still touches many families
        by_fam: dict[str, list[dict]] = defaultdict(list)
        for r in rows:
            by_fam[r["family"]].append(r)
        picked: list[dict] = []
        i = 0
        while len(picked) < limit and any(by_fam.values()):
            for fam in list(by_fam):
                if by_fam[fam] and len(picked) < limit:
                    picked.append(by_fam[fam].pop(0))
            i += 1
        rows = picked
    return rows


def out_path(out_dir: Path, split: str, mode: str, seed: int) -> Path:
    return out_dir / f"{split}_{mode}_seed{seed}.jsonl"


def row_key(r: dict) -> tuple:
    return (r["split"], r["family"], r["task_seed"], r["eval_seed"])


def read_done(out_dir: Path, splits: list[str], mode: str, seeds: list[int]) -> set[tuple]:
    """Keys of finished rows. A killed run can leave a half-written last line: it is dropped from the file
    (rewritten without it) so the next appended row never gets glued onto it, and that episode is re-run."""
    done = set()
    for s in splits:
        for sd in seeds:
            p = out_path(out_dir, s, mode, sd)
            if not p.exists():
                continue
            good, bad = [], 0
            for line in p.read_text().splitlines():
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                    done.add(row_key(r))
                    good.append(line)
                except (json.JSONDecodeError, KeyError):
                    bad += 1
            if bad or not p.read_text().endswith("\n"):
                p.write_text("".join(l + "\n" for l in good))
    return done


def _agg(rows: list[dict]) -> dict:
    n = len(rows)
    if not n:
        return {"n": 0}
    return {"n": n, "mean_reward": round(sum(r["reward"] for r in rows) / n, 4),
            "solved_rate": round(sum(1 for r in rows if r["reward"] >= SOLVED_AT) / n, 4)}


def summarize(out_dir: Path, splits: list[str], mode: str, seeds: list[int], meta: dict) -> dict:
    rows: list[dict] = []
    for s in splits:
        for sd in seeds:
            p = out_path(out_dir, s, mode, sd)
            if p.exists():
                for line in p.read_text().splitlines():
                    try:
                        rows.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass
    calls = sum(r.get("n_tool_calls", 0) for r in rows)
    terr = sum(r.get("n_tool_errors", 0) for r in rows)
    pcalls = sum(r.get("n_python_calls", 0) for r in rows)
    perr = sum(r.get("n_python_errors", 0) for r in rows)
    per_split = {s: _agg([r for r in rows if r["split"] == s]) for s in splits}
    per_family = {}
    for s in splits:
        fams = sorted({r["family"] for r in rows if r["split"] == s})
        per_family[s] = {f: _agg([r for r in rows if r["split"] == s and r["family"] == f]) for f in fams}
    per_seed = {}
    for sd in seeds:
        per_seed[str(sd)] = _agg([r for r in rows if r["eval_seed"] == sd])
    seed_means = [v["mean_reward"] for v in per_seed.values() if v.get("n")]
    hashes = {}
    for s in splits:
        items = sorted({(r["task_id"], r.get("task_weight_hash", "")) for r in rows if r["split"] == s})
        hashes[s] = hashlib.sha256(json.dumps(items).encode()).hexdigest()[:16]
    summary = {
        **meta,
        "n_episodes": len(rows),
        "overall": _agg(rows),
        "per_split": per_split,
        "per_family": per_family,
        "per_seed": per_seed,
        "seed_mean_of_means": round(statistics.mean(seed_means), 4) if seed_means else None,
        "seed_std_of_means": round(statistics.pstdev(seed_means), 4) if len(seed_means) > 1 else None,
        "stop_reasons": dict(Counter(r["stop_reason"] for r in rows)),
        "submitted_rate": round(sum(1 for r in rows if r.get("submitted")) / len(rows), 4) if rows else None,
        "tool_calls": calls, "tool_errors": terr,
        "tool_error_rate": round(terr / calls, 4) if calls else 0.0,
        "python_calls": pcalls, "python_errors": perr,
        "python_error_rate": round(perr / pcalls, 4) if pcalls else 0.0,
        "mean_turns": round(statistics.mean(r.get("n_turns", 0) for r in rows), 3) if rows else None,
        "sum_episode_wall_time_sec": round(sum(r.get("wall_time_sec", 0.0) for r in rows), 1),
        "task_set_hash_per_split": hashes,  # equal across two runs => both models saw identical networks
    }
    return summary


def print_summary(s: dict) -> None:
    o = s["overall"]
    print("\n=== wsp_py eval summary ===")
    print(f"model={s.get('model')} mode={s.get('mode')} seeds={s.get('seeds')} episodes={s['n_episodes']}")
    if o.get("n"):
        print(f"overall: mean_reward={o['mean_reward']:.4f} solved(>=0.95)={o['solved_rate']:.3f} "
              f"seed-mean={s['seed_mean_of_means']} +/- {s['seed_std_of_means']}")
    for sp, a in s["per_split"].items():
        if a.get("n"):
            print(f"  {sp:9s} n={a['n']:4d} mean={a['mean_reward']:.4f} solved={a['solved_rate']:.3f}")
    for sp, fams in s["per_family"].items():
        for f, a in fams.items():
            print(f"    {sp:8s} {f:22s} n={a['n']:3d} mean={a['mean_reward']:.3f} solved={a['solved_rate']:.2f}")
    print(f"stop_reasons={s['stop_reasons']}")
    print(f"tool_error_rate={s['tool_error_rate']} ({s['tool_errors']}/{s['tool_calls']}) "
          f"python_error_rate={s['python_error_rate']} ({s['python_errors']}/{s['python_calls']})")
    print(f"wall_time_sec(run)={s.get('run_wall_time_sec')} sum_episode_wall={s['sum_episode_wall_time_sec']}")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--base-url", default=os.environ.get("VLLM_BASE_URL", "http://localhost:8000/v1"))
    ap.add_argument("--model", default=DEFAULT_MODEL, help="served model name (e.g. a LoRA module name like ep2)")
    ap.add_argument("--splits", default="all",
                    help="comma list of test,hard,transfer,modelzoo; 'all' = test,hard,transfer (modelzoo is opt-in: "
                         "--splits modelzoo or --splits all,modelzoo)")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--data-dir", type=Path, help="Directory containing the evaluation JSONL files")
    ap.add_argument("--mode", choices=["noreason", "reason"], default="noreason",
                    help="chat_template_kwargs.enable_thinking = (mode == reason)")
    ap.add_argument("--send-reasoning", choices=["auto", "0", "1"], default="auto",
                    help="send earlier-turn reasoning_content back in history; auto = on in reason mode, off in noreason")
    ap.add_argument("--seeds", default="0,1,2", help="eval (sampling) seeds, comma separated")
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--repetition-penalty", type=float, default=None)
    ap.add_argument("--max-turns", type=int, default=15)
    ap.add_argument("--max-output-tokens", type=int, default=8192, help="per assistant turn (weditor: 8192)")
    ap.add_argument("--context-limit", type=int, default=CONTEXT_WINDOW, help="vLLM --max-model-len")
    ap.add_argument("--context-margin", type=int, default=512)
    ap.add_argument("--max-no-tool-streak", type=int, default=3)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None, help="max tasks per split (round-robin over families)")
    ap.add_argument("--resume", action="store_true", help="skip (split,family,task_seed,eval_seed) rows already in the output files")
    ap.add_argument("--python-timeout", type=int, default=5)
    ap.add_argument("--http-timeout", type=float, default=900.0)
    ap.add_argument("--retries", type=int, default=5)
    ap.add_argument("--retry-delay", type=float, default=0.5)
    ap.add_argument("--build-threads", type=int, default=1,
                    help="torch threads while building tasks; keep fixed (transfer CNNs depend on it)")
    return ap.parse_args(argv)


def main(argv=None, *, frozen_weights: Path | None = None) -> dict:
    args = parse_args(argv)
    splits: list[str] = []
    for tok in (t.strip() for t in args.splits.split(",") if t.strip()):
        for sp in (ALL_SPLITS if tok == "all" else [tok]):
            if sp not in splits:
                splits.append(sp)
    bad = [s for s in splits if s not in SPLIT_FILES]
    if bad:
        raise SystemExit(f"unknown split(s) {bad}; choose from {list(SPLIT_FILES)} or 'all'")
    seeds = [int(x) for x in args.seeds.split(",") if x.strip() != ""]
    if not seeds:
        raise SystemExit("--seeds is empty")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    send = (args.mode == "reason") if args.send_reasoning == "auto" else args.send_reasoning == "1"
    cfg = {"base_url": args.base_url, "model": args.model, "mode": args.mode, "send_reasoning": send,
           "temperature": args.temperature, "top_p": args.top_p, "top_k": args.top_k,
           "repetition_penalty": args.repetition_penalty, "max_turns": args.max_turns,
           "max_output_tokens": args.max_output_tokens, "context_limit": args.context_limit,
           "context_margin": args.context_margin, "max_no_tool_streak": args.max_no_tool_streak,
           "python_timeout": args.python_timeout, "http_timeout": args.http_timeout, "retries": args.retries,
           "retry_delay": args.retry_delay, "build_threads": args.build_threads}
    cfg["frozen_weights"] = frozen_weights
    done = read_done(out_dir, splits, args.mode, seeds) if args.resume else set()
    jobs = []
    for s in splits:
        for row in load_rows(s, args.limit, args.data_dir):
            for sd in seeds:
                if (s, row["family"], row["seed"], sd) in done:
                    continue
                jobs.append({"split": s, "row": row, "eval_seed": sd, "cfg": cfg})
    if any(job["split"] == "modelzoo" for job in jobs):
        from . import modelzoo_eval

        # Populate the shared cache once before spawning episode workers.
        modelzoo_eval.load_pool()
        modelzoo_eval.mnist()
    print(f"[eval_runner] model={args.model} mode={args.mode} send_reasoning={send} splits={splits} seeds={seeds} "
          f"to_run={len(jobs)} skipped_by_resume={len(done)} concurrency={args.concurrency} -> {out_dir}", flush=True)
    t0 = time.time()
    if not args.resume:  # a fresh run must not append to stale files
        for s in splits:
            for sd in seeds:
                p = out_path(out_dir, s, args.mode, sd)
                if p.exists():
                    p.unlink()
    handles: dict[Path, Any] = {}

    def record(res: dict) -> None:
        p = out_path(out_dir, res["split"], args.mode, res["eval_seed"])
        if p not in handles:
            handles[p] = open(p, "a")
        handles[p].write(json.dumps(res) + "\n")
        handles[p].flush()

    finished = 0
    try:
        if args.concurrency <= 1 or len(jobs) <= 1:
            for j in jobs:
                record(run_episode(j))
                finished += 1
        else:
            ctx = mp.get_context("spawn")  # fresh interpreters: no inherited torch/OpenMP state
            with cf.ProcessPoolExecutor(max_workers=args.concurrency, mp_context=ctx) as pool:
                futs = {pool.submit(run_episode, j): j for j in jobs}
                for fut in cf.as_completed(futs):
                    j = futs[fut]
                    try:
                        res = fut.result()
                    except (Exception, SystemExit) as exc:  # noqa: BLE001 - a dead/exiting worker must not kill the run
                        res = {"split": j["split"], "family": j["row"]["family"], "task_id": j["row"]["task_id"],
                               "task_seed": j["row"]["seed"], "eval_seed": j["eval_seed"], "model": args.model,
                               "mode": args.mode, "reward": 0.0, "solved": False, "submitted": False,
                               "stop_reason": "worker_error", "error": f"{type(exc).__name__}: {exc}",
                               "n_turns": 0, "wall_time_sec": 0.0}
                    record(res)
                    finished += 1
                    if finished % 20 == 0:
                        print(f"[eval_runner] {finished}/{len(jobs)} episodes", flush=True)
    finally:
        for h in handles.values():
            h.close()
    wall = round(time.time() - t0, 1)
    meta = {"model": args.model, "base_url": args.base_url, "mode": args.mode, "send_reasoning": send,
            "splits": splits, "seeds": seeds, "temperature": args.temperature, "top_p": args.top_p,
            "top_k": args.top_k, "repetition_penalty": args.repetition_penalty, "max_turns": args.max_turns,
            "max_output_tokens": args.max_output_tokens, "context_limit": args.context_limit,
            "limit": args.limit, "resumed": bool(args.resume), "episodes_run_this_invocation": finished,
            "run_wall_time_sec": wall}
    meta["task_source"] = "frozen" if frozen_weights else "generated"
    summary = summarize(out_dir, splits, args.mode, seeds, meta)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print_summary(summary)
    return summary


if __name__ == "__main__":
    main()
    sys.exit(0)

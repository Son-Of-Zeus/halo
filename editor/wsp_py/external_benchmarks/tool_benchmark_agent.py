#!/usr/bin/env python3
"""Tool-calling connector for the official WeightBench and WEBench harnesses.

Drop-in replacement for Uthay's ``WSP-Experiments/1a/benchmark_agent.py``. Same two entry points
(``weightbench`` and ``webench``), same official neural nets, prompts and graders, but the model acts through
the EXACT two tools ``ep1`` was SFT'd and evaluated on (``run_python`` + ``submit``, OpenAI ``tools=[...]``,
``tool_choice="auto"``, ``role: "tool"`` replies) instead of plain-text fenced python blocks.

    # WeightBench: launched BY the official harness as ``--agent cmd`` (cwd = its sandboxed workdir)
    python tool_benchmark_agent.py weightbench --url http://127.0.0.1:8000/v1 --model ep1 \
        --prompt-file PROMPT.md --max-turns 200
    # WEBench: drives the official Episode/run_episode loop
    python tool_benchmark_agent.py webench --url http://127.0.0.1:8000/v1 --model ep1 \
        --prompt-file <case>/original-harness/contract.fields.json --harness <WEBench>/webench_harness \
        --output <dir>

The loop mirrors ``editor/wsp_py/eval_runner.py`` turn for turn (nudge "Call a tool, or call submit." after a reply
without a tool call, 3 in a row -> ``no_tool_calls``; ``finish_reason == length`` -> truncation nudge, 3 in a row ->
``truncation``; malformed / unknown tool calls get a clean ``Error:`` tool message; context guard and
``max_turns`` end the episode and the work is graded as it stands; reasoning is read from ``reasoning_content`` or
``reasoning`` and sent back as ``reasoning_content`` in ``reason`` mode).

It is deliberately a SINGLE stdlib-only file: the official WeightBench harness runs the agent inside a sandbox
where the repo is not readable, so the file is copied next to the agent venv (see run_brev_external_eval.sh).
Unit tests (tests/test_external_adapter.py) assert that SYSTEM / TOOL_SCHEMAS / NUDGE below are byte-identical to
``editor/wsp_py/{solver,env,eval_runner}.py`` so the copy cannot drift.

No secrets are read, logged or stored: an optional bearer token may be given in $VLLM_API_KEY and is only sent as
a header.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

DEFAULT_MODEL = "nvidia/Nemotron-Orchestrator-8B"
NUDGE = "Call a tool, or call submit."
TRUNC_NUDGE = "Your last reply was cut off at the output limit. Reply now with a short plan and one tool call."
CONTEXT_WINDOW = 40960  # vLLM --max-model-len used by every wsp_py launcher
WB_SUBMITTED_MARK = "submission stored"  # the official WeightBench server's reply to a stored submission

# --- copied verbatim from editor/wsp_py/solver.py (SYSTEM) and editor/wsp_py/env.py (TOOL_SCHEMAS); tests pin them ---
SYSTEM = 'You are a weight-surgery agent. You edit and inspect a small trained neural network through exactly two tools: run_python(code) runs Python in a persistent sandbox that holds the live `model` (a torch.nn.Module), its `state_dict`, a small `probe_x`/`probe_y` batch (never the hidden test split), and `task_meta`; edits to `model` persist across calls. submit(answer, refuse, reason) freezes your work and runs the hidden grader. Inspect with run_python first, reason from the real output, make the edit, verify on the probe, then submit.'

TOOL_SCHEMAS = json.loads(r'''[
 {
  "type": "function",
  "function": {
   "name": "run_python",
   "description": "Execute Python in a persistent sandbox that holds the target network. Available names: torch, numpy (np), math, model (the live torch.nn.Module you are editing), state_dict (model.state_dict()), probe_x, probe_y (a small probe batch; never the hidden test split), and task_meta (layer names, shapes, class names). Edits to model persist across calls. print() to inspect. 5s timeout; output truncated to 4000 chars.",
   "parameters": {
    "type": "object",
    "additionalProperties": false,
    "properties": {
     "code": {
      "type": "string",
      "description": "Python code to execute."
     }
    },
    "required": [
     "code"
    ]
   }
  }
 },
 {
  "type": "function",
  "function": {
   "name": "submit",
   "description": "Freeze the current model and/or answer and run the hidden deterministic grader on held-out test data. Returns a score in [0.0, 1.0]. For an impossible request, call with refuse=True and a reason.",
   "parameters": {
    "type": "object",
    "additionalProperties": false,
    "properties": {
     "answer": {
      "type": "string",
      "description": "Free-text answer for diagnostic tasks."
     },
     "refuse": {
      "type": "boolean",
      "description": "True to refuse an impossible request."
     },
     "reason": {
      "type": "string",
      "description": "Why the request is refused."
     }
    },
    "required": []
   }
  }
 }
]''')


# ----------------------------------------------------------------------------- benchmark addenda
# Appended to the benchmark's own, untouched prompt (Uthay's connector does the same). They only say how the two
# tools map onto the official interface; no hint about solving any task.
WEIGHTBENCH_ADDENDUM = (
    "\n\nFor this connection you act through exactly two tools instead of a shell. "
    "run_python(code) runs your Python in a NEW process inside your existing WeightBench working directory "
    "(TASK.md, the public files and the official wb.py client are there; variables do not persist between calls, "
    "files do) and returns the exit code, stdout and stderr. Use it for numerical work and to call the official "
    "client, e.g. subprocess.run([sys.executable, 'wb.py', 'budget'], capture_output=True, text=True). "
    "The run_python description mentions a persistent `model`; here there is no such object, only the files in the "
    "working directory. Submissions are made only with wb.py (submit-report / submit-refusal / submit-delta). "
    "When wb.py has answered 'submission stored', call the submit tool (its `answer` is a one-line summary) to end "
    "the episode; the `submit` tool does not grade anything by itself."
)
WEBENCH_ADDENDUM = (
    "\n\nFor this connection you act through exactly two tools instead of fenced blocks; every other rule above is "
    "unchanged. run_python(code) is the ```python block: pass only the code, and its first line must still be "
    "'# WHY: <what this computes and why>'. It runs in the same sandbox (new process per call, files under /work "
    "persist, W preloaded). To send the other official actions (check, execute) call run_python with the complete "
    "official block as `code`, for example a string made of three backticks, the word check, a newline, "
    "{\"file\": \"%(path)s\"}, a newline and three backticks. The submit tool is the ```submit block for %(path)s: "
    "it ends the episode and the file is graded as it is. Its `answer` is your final report (design, what you "
    "measured, what you inferred, what you are unsure about). The run_python description mentions a persistent "
    "`model`; here there is no such object."
)

BLOCK_RE = re.compile(r"```(python|execute|check|submit)[ \t]*\n(.*?)\n[ \t]*```", re.S)  # same as harness/episode.py
FENCE_LINE_RE = re.compile(r"(?m)^[ \t]*```")
PY_FENCE_RE = re.compile(r"```(?:python|py)\s*\n(.*?)```", re.S | re.I)  # the same pattern Uthay's connector uses


# ----------------------------------------------------------------------------- HTTP (stdlib only; same as eval_runner)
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


# ----------------------------------------------------------------------------- helpers (same as eval_runner)
def estimate_tokens(messages: list[dict], tools: list[dict]) -> int:
    return int(len(json.dumps(messages) + json.dumps(tools)) / 3.0) + 64


def parse_assistant(data: dict) -> dict:
    choice = data["choices"][0]
    msg = choice.get("message") or {}
    content = msg.get("content")
    if isinstance(content, list):
        content = "".join(str(p.get("text", "")) for p in content if isinstance(p, dict))
    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
    calls = []
    for i, call in enumerate(msg.get("tool_calls") or []):
        fn = call.get("function") or {}
        calls.append({"id": call.get("id") or f"call_{i}", "name": fn.get("name", ""),
                      "raw_arguments": fn.get("arguments", "")})
    return {"content": content or "", "reasoning": reasoning, "tool_calls": calls,
            "usage": data.get("usage") or {}, "finish_reason": choice.get("finish_reason")}


def parse_tool_args(raw: Any) -> tuple[dict | None, str | None]:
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


def validate_submit_args(args: dict) -> str | None:
    """Same checks eval_runner.execute_call makes for submit; returns an error text or None."""
    extra = sorted(set(args) - {"answer", "refuse", "reason"})
    if extra:
        return f"Error: submit got unexpected argument(s) {extra}; allowed: answer, refuse, reason."
    if (not isinstance(args.get("answer", ""), str) or not isinstance(args.get("reason", ""), str)
            or not isinstance(args.get("refuse", False), bool)):
        return "Error: submit needs answer:string, refuse:boolean, reason:string."
    return None


def limit_output(text: str, limit: int) -> str:
    """What the model sees of a tool result. The run_python tool description promises 'output truncated to 4000
    chars'; head AND tail are kept because Python tracebacks (the useful part) are at the end."""
    if limit <= 0 or len(text) <= limit:
        return text
    keep_tail = limit // 3
    head = text[: limit - keep_tail - 80]
    cut = len(text) - len(head) - keep_tail
    return head + f"\n...[truncated {cut} chars]...\n" + text[-keep_tail:]


def format_run(returncode: int | None, stdout: str, stderr: str, timed_out: bool, timeout: float) -> str:
    out = stdout.rstrip("\n")
    if stderr.strip():
        out += ("\n" if out else "") + "[stderr]\n" + stderr.rstrip("\n")
    if timed_out:
        out += ("\n" if out else "") + f"TimeoutError: code exceeded {timeout:g}s limit"
    elif returncode not in (0, None):
        out += ("\n" if out else "") + f"[exit code {returncode}]"
    return out or "(no output)"


# ----------------------------------------------------------------------------- backends
class Backend:
    """What the generic loop needs from a benchmark. execute() mirrors eval_runner.execute_call:
    returns (tool_message, done, is_tool_error, is_python_error)."""

    name = "backend"
    done = False

    def user_prompt(self) -> str:
        raise NotImplementedError

    def execute(self, call_name: str, args: dict, content: str) -> tuple[str, bool, bool, bool]:
        raise NotImplementedError

    def finalize(self, stop: str) -> dict:
        return {}


class WeightBenchBackend(Backend):
    """Runs inside the official WeightBench sandbox (cwd = the agent workdir with TASK.md, wb.py, public files).

    run_python(code) -> one fresh python process in cwd (same subprocess execution as Uthay's connector).
    submit(...)      -> ends the episode ONLY after wb.py reported 'submission stored'; otherwise the model is told
                        to submit with wb.py first (WeightBench grades the wb.py submission after the agent exits)."""

    name = "weightbench"

    def __init__(self, prompt_file: Path, workdir: Path | None = None, python_timeout: float = 600.0,
                 max_submit_reminders: int = 3, python_exe: str | None = None):
        self.prompt_file = Path(prompt_file)
        self.workdir = Path(workdir) if workdir else Path.cwd()
        self.python_timeout = python_timeout
        self.max_submit_reminders = max_submit_reminders
        self.python_exe = python_exe or sys.executable
        self.n_runs = 0
        self.wb_submitted = False
        self.wb_submit_count = 0
        self.submit_reminders = 0
        self.submit_without_wb = False

    def user_prompt(self) -> str:
        return (self.prompt_file.read_text() + "\n\n" + (self.workdir / "TASK.md").read_text() + WEIGHTBENCH_ADDENDUM)

    def run_code(self, code: str) -> tuple[str, bool]:
        self.n_runs += 1
        script = self.workdir / f".halocomp-turn-{self.n_runs}.py"
        script.write_text(code)
        timed_out = False
        try:
            r = subprocess.run([self.python_exe, str(script)], capture_output=True, text=True, errors="replace",
                               cwd=str(self.workdir), timeout=self.python_timeout)
            text = format_run(r.returncode, r.stdout, r.stderr, False, self.python_timeout)
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            so = exc.stdout.decode("utf-8", "replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            se = exc.stderr.decode("utf-8", "replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
            text = format_run(None, so, se, True, self.python_timeout)
        if WB_SUBMITTED_MARK in text and not timed_out:
            self.wb_submitted = True
            self.wb_submit_count += 1
        return text, timed_out

    def execute(self, call_name, args, content):
        if call_name == "run_python":
            code = args.get("code")
            if not isinstance(code, str):
                return "Error: run_python needs a string argument 'code'.", False, True, False
            text, _ = self.run_code(code)
            return text, False, False, ("[stderr]" in text or "[exit code" in text or "TimeoutError" in text)
        if call_name == "submit":
            err = validate_submit_args(args)
            if err:
                return err, False, True, False
            if self.wb_submitted:
                self.done = True
                return json.dumps({"submitted": True, "note": "episode ended; WeightBench now grades the wb.py "
                                   "submission"}), True, False, False
            self.submit_reminders += 1
            if self.submit_reminders >= self.max_submit_reminders:
                self.done = True
                self.submit_without_wb = True
                return ("Error: submit was called three times without a stored wb.py submission; the episode ends "
                        "and an episode without a submission scores 0."), True, True, False
            return ("Error: no wb.py submission has been stored yet. Submit with the official client first "
                    "(python wb.py submit-report / submit-refusal / submit-delta, run through run_python) and wait "
                    "for the 'submission stored' reply, then call submit."), False, True, False
        return f"Error: unknown tool '{call_name}'. Use run_python or submit.", False, True, False

    def finalize(self, stop):
        return {"wb_submitted": self.wb_submitted, "wb_submissions_stored": self.wb_submit_count,
                "submit_without_wb": self.submit_without_wb, "python_runs": self.n_runs}


class WEBenchBackend(Backend):
    """Maps the two tools onto the official WEBench ``Episode.step(reply)`` (reply = one fenced action block).

    run_python(code)            -> ```python block (code must keep the official '# WHY:' first line; not repaired)
    run_python("```check ...```") (a complete official block) -> passed through verbatim; this is how CHECK and
                                  EXECUTE (needed by every MAIN-condition case) are reached
    submit(answer)              -> ```submit {"file": PATH} ``` ; ``answer`` is kept as the prose before the block,
                                  exactly where an official reply carries its explanation
    The episode is graded by the harness's own _finish(); on adapter-side stops (context overflow, max turns,
    no-tool streak) the file at PATH is graded as it stands, which is what the harness does at its own limits."""

    name = "webench"

    def __init__(self, harness: Path, prompt_file: Path, output: Path, episode=None):
        self.harness = Path(harness)
        self.output = Path(output)
        if episode is None:
            sys.path.insert(0, str(self.harness))
            from harness.episode import Episode  # type: ignore  # official WEBench harness

            try:
                from harness.episode import BLOCK as official_block  # type: ignore
            except ImportError:
                official_block = BLOCK_RE
            episode = Episode(prompt_file, self.output)
            self.block = official_block
        else:
            self.block = BLOCK_RE
        self.episode = episode
        self.replies: list[dict] = []

    @property
    def done(self) -> bool:  # type: ignore[override]
        return bool(self.episode.done)

    def user_prompt(self) -> str:
        return self.episode.prompt + WEBENCH_ADDENDUM % {"path": self.episode.submit_path}

    @staticmethod
    def _prose(content: str) -> str:
        content = (content or "").strip().replace("```", "` ` `")
        return content + "\n\n" if content else ""

    def _step(self, reply: str) -> str:
        obs = self.episode.step(reply)
        self.replies.append({"reply": reply[:4000], "obs_chars": len(obs)})
        return obs

    def execute(self, call_name, args, content):
        if call_name == "run_python":
            code = args.get("code")
            if not isinstance(code, str):
                return "Error: run_python needs a string argument 'code'.", False, True, False
            stripped = code.strip()
            m = self.block.fullmatch(stripped)
            if m:  # a complete official action block: pass through unchanged (check / execute / python / submit)
                obs = self._step(self._prose(content) + stripped)
                return obs, self.done, False, m.group(1) == "python" and _looks_failed(obs)
            if FENCE_LINE_RE.search(code):
                return ("Error: run_python code must not contain a line that starts with three backticks "
                        "(it would end the python block early)."), False, True, False
            reply = self._prose(content) + "```python\n" + code.rstrip("\n") + "\n```"
            obs = self._step(reply)
            return obs, self.done, False, _looks_failed(obs)
        if call_name == "submit":
            err = validate_submit_args(args)
            if err:
                return err, False, True, False
            if args.get("refuse"):
                return ("Error: refusing is not an action in WEBench. Write the answer file and call submit "
                        "without refuse."), False, True, False
            path = self.episode.submit_path
            report = args.get("answer") or content
            reply = self._prose(report) + "```submit\n" + json.dumps({"file": path}) + "\n```"
            obs = self._step(reply)
            return obs, self.done, False, False
        return f"Error: unknown tool '{call_name}'. Use run_python or submit.", False, True, False

    def finalize(self, stop):
        ep = self.episode
        info: dict[str, Any] = {"ended_by_harness": bool(ep.done)}
        if not ep.done:  # adapter-side stop: grade the file at PATH as it stands (the harness's own limit behaviour)
            try:
                ep._finish("adapter stop: " + stop)
                ep._log({"event": "end", **ep.result})
                ep.events.close()
            except Exception as exc:  # noqa: BLE001 - never lose the run's trace over a grading problem
                info["finalize_error"] = f"{type(exc).__name__}: {exc}"
        res = getattr(ep, "result", None) or {}
        info.update({k: res.get(k) for k in ("gates_met", "grader_error", "ended_by", "replies_used", "passes_used",
                                             "samples_used", "tool_seconds")})
        return info


def _looks_failed(obs: str) -> bool:
    return "[stderr]" in obs or "Traceback" in obs or "[exit code" in obs or obs.startswith("Not run:")


# ----------------------------------------------------------------------------- the generic tool loop
def run_loop(backend: Backend, cfg: dict, emit=None, post=post_chat) -> dict:
    """Drive one episode. ``emit(record)`` receives one JSON-able dict per event (turn / tool result / summary)."""
    emit = emit or (lambda rec: None)
    started = time.time()
    messages: list[dict] = []
    if cfg.get("system", "wsp") == "wsp":
        messages.append({"role": "system", "content": SYSTEM})
    messages.append({"role": "user", "content": backend.user_prompt()})
    send_reasoning = cfg["send_reasoning"]
    limit = int(cfg["context_limit"]) - int(cfg["max_tokens"]) - int(cfg["context_margin"])
    stop, error = "max_turns", None
    no_tool_streak = trunc_streak = 0
    n_calls = n_tool_err = n_py = n_py_err = n_submit = n_turns = 0
    last_total = max_prompt = completion_total = prompt_total = 0
    for turn in range(int(cfg["max_turns"])):
        est = estimate_tokens(messages, TOOL_SCHEMAS)
        if est > limit or (last_total and last_total + 256 > limit):
            stop = "context_overflow"
            break
        payload: dict[str, Any] = {
            "model": cfg["model"], "messages": messages, "tools": TOOL_SCHEMAS, "tool_choice": "auto",
            "max_tokens": cfg["max_tokens"], "temperature": cfg["temperature"], "seed": cfg["seed"],
            "chat_template_kwargs": {"enable_thinking": cfg["reasoning_mode"] == "reason"},
        }
        if cfg.get("top_p") is not None:
            payload["top_p"] = cfg["top_p"]
        if cfg.get("repetition_penalty") not in (None, 1.0):
            payload["repetition_penalty"] = cfg["repetition_penalty"]
        t0 = time.monotonic()
        try:
            data = post(cfg["url"], payload, cfg["http_timeout"], cfg["retries"], cfg["retry_delay"])
            out = parse_assistant(data)
        except ApiError as exc:
            stop = "context_overflow" if is_context_error(exc) else "api_error"
            error = str(exc)
            emit({"type": "halocomp.turn", "turn": turn + 1, "error": error})
            break
        except Exception as exc:  # noqa: BLE001
            stop, error = "api_error", f"bad response: {type(exc).__name__}: {exc}"
            emit({"type": "halocomp.turn", "turn": turn + 1, "error": error})
            break
        n_turns += 1
        usage = out["usage"]
        pt, ct = int(usage.get("prompt_tokens", 0) or 0), int(usage.get("completion_tokens", 0) or 0)
        max_prompt = max(max_prompt, pt)
        prompt_total += pt
        completion_total += ct
        last_total = pt + ct
        asst: dict[str, Any] = {"role": "assistant", "content": out["content"]}
        if send_reasoning and out["reasoning"].strip():
            asst["reasoning_content"] = out["reasoning"]
        calls = out["tool_calls"]
        if not out["content"] and not calls:
            asst["content"] = "[empty response]"
        if not calls and cfg.get("accept_fenced_fallback"):
            blocks = PY_FENCE_RE.findall(out["content"])
            if len(blocks) == 1:  # opt-in, identical for every model: treat ONE fenced python block as run_python
                calls = [{"id": f"call_fb{turn}", "name": "run_python",
                          "raw_arguments": json.dumps({"code": blocks[0]})}]
        if calls:
            asst["tool_calls"] = [{"id": c["id"], "type": "function",
                                   "function": {"name": c["name"],
                                                "arguments": c["raw_arguments"] if isinstance(c["raw_arguments"], str)
                                                else json.dumps(c["raw_arguments"])}} for c in calls]
        messages.append(asst)
        truncated = out["finish_reason"] == "length"
        emit({"type": "halocomp.turn", "turn": turn + 1, "elapsed_s": round(time.monotonic() - t0, 3),
              "content": out["content"], "reasoning": out["reasoning"],
              "tool_calls": [{"id": c["id"], "name": c["name"], "arguments": c["raw_arguments"]} for c in calls],
              "finish_reason": out["finish_reason"], "prompt_tokens": pt, "completion_tokens": ct,
              "chat_template_kwargs": payload["chat_template_kwargs"]})
        trunc_streak = trunc_streak + 1 if truncated else 0
        if trunc_streak >= 3:
            stop = "truncation"
            break
        if not calls:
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
        finished_by = None
        for c in calls:
            n_calls += 1
            args, perr = parse_tool_args(c["raw_arguments"])
            if perr is not None:
                text, is_done, terr, pyerr = "Error: " + perr, False, True, False
            else:
                try:
                    text, is_done, terr, pyerr = backend.execute(c["name"], args, out["content"])
                except Exception as exc:  # noqa: BLE001 - a backend fault must not kill the trace
                    text, is_done, terr, pyerr = f"Error: tool failed: {type(exc).__name__}: {exc}", False, True, False
            n_tool_err += int(terr)
            if c["name"] == "run_python" and not terr:
                n_py += 1
                n_py_err += int(pyerr)
            if c["name"] == "submit":
                n_submit += 1
            shown = limit_output(text, int(cfg["tool_output_chars"]))
            messages.append({"role": "tool", "tool_call_id": c["id"], "name": c["name"], "content": shown})
            ended = bool(is_done or backend.done)
            emit({"type": "halocomp.tool_result", "turn": turn + 1, "call_id": c["id"], "name": c["name"],
                  "arguments": args, "output_chars": len(text), "output": text, "shown_to_model": shown,
                  "tool_error": terr, "python_error": pyerr, "done": ended})
            if ended:
                done = True
                finished_by = c["name"]
                break  # later calls in the same reply are ignored: the episode is over
        if done:
            if getattr(backend, "submit_without_wb", False):
                stop = "submit_without_wb"
            elif finished_by == "submit":
                stop = "submit"
            else:
                stop = "episode_end"  # e.g. WEBench reply / tool-time limit, or a submit block sent via run_python
            break
    final = backend.finalize(stop)
    summary = {"type": "halocomp.summary", "benchmark": backend.name, "model": cfg["model"],
               "reasoning_mode": cfg["reasoning_mode"], "stop_reason": stop, "error": error, "n_turns": n_turns,
               "n_tool_calls": n_calls, "n_tool_errors": n_tool_err, "n_python_calls": n_py,
               "n_python_errors": n_py_err, "n_submit_calls": n_submit, "max_prompt_tokens": max_prompt,
               "prompt_tokens_total": prompt_total, "completion_tokens_total": completion_total,
               "wall_time_sec": round(time.time() - started, 3), **final}
    emit(summary)
    return summary


# ----------------------------------------------------------------------------- entry points
def config_from_args(args) -> dict:
    mode = args.reasoning_mode
    send = (mode == "reason") if args.send_reasoning == "auto" else args.send_reasoning == "1"
    return {"url": args.url, "model": args.model, "max_turns": args.max_turns, "max_tokens": args.max_tokens,
            "temperature": args.temperature, "seed": args.seed, "top_p": args.top_p,
            "repetition_penalty": args.repetition_penalty, "reasoning_mode": mode, "send_reasoning": send,
            "context_limit": args.context_limit, "context_margin": args.context_margin,
            "max_no_tool_streak": args.max_no_tool_streak, "tool_output_chars": args.tool_output_chars,
            "http_timeout": args.http_timeout, "retries": args.retries, "retry_delay": args.retry_delay,
            "system": args.system, "accept_fenced_fallback": args.accept_fenced_fallback}


class JsonStderr:
    """The official harness merges stderr into the transcript and quarantines a run on any non-JSON line, so a stray
    warning or traceback is turned into a JSON event instead."""

    def write(self, text: str) -> int:
        if text.strip():
            print(json.dumps({"type": "halocomp.stderr", "text": text.rstrip("\n")[-4000:]}), flush=True)
        return len(text)

    def flush(self) -> None:
        pass


def run_weightbench(args, post=post_chat) -> dict:
    """Prints ONLY JSON lines in Codex-event style (the harness is started with --agent-transcript-format
    codex-json and quarantines a run if any stdout line is not valid JSON)."""
    sys.stderr = JsonStderr()
    backend = WeightBenchBackend(args.prompt_file, Path.cwd(), args.python_timeout)
    log = open(args.log, "a") if args.log else None

    def emit(rec: dict) -> None:
        t = rec.get("type")
        events = []
        if t == "halocomp.turn":
            if rec.get("content"):
                events.append({"type": "item.completed", "item": {"type": "agent_message", "text": rec["content"]}})
            if args.audit_reasoning and rec.get("reasoning"):
                events.append({"type": "item.completed", "item": {"type": "reasoning", "text": rec["reasoning"]}})
            events.append(rec)
        elif t == "halocomp.tool_result":
            if rec["name"] == "run_python" and isinstance(rec["arguments"], dict) and isinstance(rec["arguments"].get("code"), str):
                code = rec["arguments"]["code"]
                events.append({"type": "item.started", "item": {"type": "command_execution", "command": code}})
                events.append({"type": "item.completed", "item": {"type": "command_execution", "command": code,
                                                                     "output": rec["output"]}})
            elif rec["name"] == "submit":
                text = (rec["arguments"] or {}).get("answer", "") if isinstance(rec["arguments"], dict) else ""
                events.append({"type": "item.completed", "item": {"type": "agent_message", "text": str(text)}})
            events.append({k: v for k, v in rec.items() if k not in ("output",)})
        else:
            events.append(rec)
        for e in events:
            line = json.dumps(e)
            print(line, flush=True)
            if log:
                log.write(line + "\n")
                log.flush()

    try:
        return run_loop(backend, config_from_args(args), emit, post)
    finally:
        if log:
            log.close()


def run_webench(args, post=post_chat) -> dict:
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    backend = WEBenchBackend(args.harness, args.prompt_file, out)
    with (out / "inference.jsonl").open("a") as log:
        def emit(rec: dict) -> None:
            log.write(json.dumps(rec) + "\n")
            log.flush()
        summary = run_loop(backend, config_from_args(args), emit, post)
    (out / "adapter_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    return summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("benchmark", choices=["weightbench", "webench"])
    p.add_argument("--url", required=True, help="OpenAI-compatible base URL incl. /v1, e.g. http://127.0.0.1:8000/v1")
    p.add_argument("--model", required=True, help=f"served model name: base = {DEFAULT_MODEL}, or a LoRA module such as ep1")
    p.add_argument("--prompt-file", type=Path, required=True,
                   help="weightbench: PROMPT.md; webench: <case>/original-harness/contract.fields.json")
    p.add_argument("--harness", type=Path, help="webench: <WEBench checkout>/webench_harness")
    p.add_argument("--output", type=Path, help="webench: episode output dir (events.jsonl, result.json, inference.jsonl)")
    p.add_argument("--max-turns", type=int, default=None,
                   help="model turns (default: 200 weightbench = the harness default, 90 webench = the official reply limit)")
    p.add_argument("--max-tokens", type=int, default=8192, help="per assistant turn (eval_runner: 8192)")
    p.add_argument("--reasoning-mode", choices=["reason", "noreason"], default="noreason",
                   help="chat_template_kwargs.enable_thinking = (mode == reason)")
    p.add_argument("--send-reasoning", choices=["auto", "0", "1"], default="auto",
                   help="send earlier-turn reasoning_content back; auto = on in reason mode (as eval_runner)")
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--top-p", type=float, default=None)
    p.add_argument("--repetition-penalty", type=float, default=None)
    p.add_argument("--context-limit", type=int, default=CONTEXT_WINDOW, help="vLLM --max-model-len")
    p.add_argument("--context-margin", type=int, default=512)
    p.add_argument("--max-no-tool-streak", type=int, default=3)
    p.add_argument("--tool-output-chars", type=int, default=4000,
                   help="max chars of a tool result shown to the model (the run_python description says 4000); 0 = no cut")
    p.add_argument("--python-timeout", type=float, default=600.0, help="weightbench: seconds per run_python call")
    p.add_argument("--system", choices=["wsp", "none"], default="wsp",
                   help="wsp = the exact SYSTEM prompt ep1 was trained with; none = no system message")
    p.add_argument("--accept-fenced-fallback", action="store_true",
                   help="OFF by default. If set, ONE fenced python block in a reply without a tool call is run as run_python "
                        "(apply to every model alike or to none)")
    p.add_argument("--audit-reasoning", action="store_true",
                   help="weightbench: also print reasoning as audited codex 'reasoning' items (default: kept only in the "
                        "halocomp.turn record, not audited)")
    p.add_argument("--log", type=Path, help="weightbench: also append every event to this file")
    p.add_argument("--http-timeout", type=float, default=900.0)
    p.add_argument("--retries", type=int, default=5)
    p.add_argument("--retry-delay", type=float, default=0.5)
    return p


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.max_turns is None:
        args.max_turns = 200 if args.benchmark == "weightbench" else 90
    if args.benchmark == "webench":
        if not args.output or not args.harness:
            parser.error("webench requires --output and --harness")
        run_webench(args)
    else:
        try:
            run_weightbench(args)
        except Exception as exc:  # noqa: BLE001 - keep stdout valid JSON for the harness audit
            print(json.dumps({"type": "halocomp.error", "error": f"{type(exc).__name__}: {exc}"}), flush=True)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""One wsp_py GRPO episode: the trusted task, its subprocess sandbox, the two tools and the reward.

Pure Python + torch, no Halo import, so it runs under CPU pytest; grpo_env.py adapts it to Halo 1.3.0.

Reward v4 (computed once, when the episode ends):

1. verifier = the exact wsp_py grader in [0, 1] on the submitted (or, after max_turns / a text-only reply, the
   as-it-stands) weights, loaded into a fresh copy of the network.
2. HARD FLOOR: if any executed run_python code in the episode contains a banned gradient/optimizer token
   (find_banned), reward = REWARD_FLOOR = -1.0 (v3 gave 0.0, which let a penalised gradient-free episode
   improve by cheating; now a cheat is never better than any other rollout).
3. Otherwise reward = max(REWARD_FLOOR, min(1, verifier) - total_penalty) with
   total_penalty = py_error_penalty + loop_penalty + non_submit_penalty + unclosed_think_penalty:

   * py_error_penalty       = 0.05 x python error turns, UNCAPPED (an error turn is an assistant turn in which at
     least one run_python call returned a traceback / timeout: [stderr] in the output);
   * loop_penalty           = 0.10 x loop_repeats, where a repeat is a run_python call whose code.strip()
     equals an earlier call of the same episode (1st occurrence 0, 2nd -0.10, 3rd -0.20 cumulative, ...);
   * non_submit_penalty     = 0.15 if the episode ended without submit (graded as it stands, minus this);
   * unclosed_think_penalty = 0.15 x assistant turns that opened <think> and never closed it (see
     is_unclosed_think_turn).

   grpo_env.py additionally lets Halo charge its own no_tool_use_penalty / turn_overflow_penalty /
   length_cutoff_penalty (YAML magnitudes, subtracted by Halo) and folds the sum back under the same -1.0 floor.
"""
from __future__ import annotations

import json
import os
import shutil
import tempfile
from dataclasses import dataclass, field
from typing import Any

import torch

from . import grpo_tasks as GT
from .env import TOOL_SCHEMAS
from .grpo_sandbox import DEFAULT_GRACE_S, DEFAULT_TIMEOUT_S, SubprocessSandbox, write_bundle

# Byte-identical to editor/wsp_py/solver.py SYSTEM, the system turn of every sft_v3_train.jsonl row (tested).
SYSTEM_PROMPT = (
    "You are a weight-surgery agent. You edit and inspect a small trained neural network through "
    "exactly two tools: run_python(code) runs Python in a persistent sandbox that holds the live "
    "`model` (a torch.nn.Module), its `state_dict`, a small `probe_x`/`probe_y` batch (never the "
    "hidden test split), and `task_meta`; edits to `model` persist across calls. submit(answer, "
    "refuse, reason) freezes your work and runs the hidden grader. Inspect with run_python first, "
    "reason from the real output, make the edit, verify on the probe, then submit."
)
RUN_PYTHON_SCHEMA = TOOL_SCHEMAS[0]["function"]
SUBMIT_SCHEMA = TOOL_SCHEMAS[1]["function"]

# The v3 audit list build_dataset_v2.BANNED without "sys.exit" (not a gradient token; the sandbox already survives
# it). Kept for reference/tests; the reward uses the tightened token-aware detector find_banned() below.
BANNED_GRAD_TOKENS = (
    "torch.optim", ".backward(", "requires_grad", "torch.autograd", "autograd.grad", "enable_grad", "loss.",
    "Adam", "SGD", ".grad", "grad_enabled",
)
PY_ERROR_PENALTY = 0.05            # per python error TURN, uncapped in v4 (v3 capped the total at 0.20)
LOOP_REPEAT_PENALTY = 0.10         # per repeat of an identical (stripped) run_python code earlier in the episode
NON_SUBMIT_PENALTY = 0.15          # episode ended without a submit call
UNCLOSED_THINK_PENALTY = 0.15      # per assistant turn with an unclosed <think> / forever-thinking turn
REWARD_FLOOR = -1.0                # lowest possible reward; also the reward of any banned-gradient-token episode
SOLVED_AT = 0.95
# Equal to halo.inference.response.ENGINE_CUT_FINISH_REASONS and halo.rewards.samples.CUT_TOOL_CALLS_KEY (this module
# imports no Halo; the adapter test asserts the equality).
ENGINE_CUT_FINISH_REASONS = ("length", "abort")
CUT_TOOL_CALLS_KEY = "cut_tool_calls"
ALREADY_SUBMITTED = "Error: not executed: this episode was already submitted."


# Tightened detector (approved 12 Dec 2026). Code is parsed with ``tokenize`` so comments and string literals are
# ignored, except string arguments of getattr/setattr/hasattr (dynamic access such as getattr(loss, "backward")).
# On a SyntaxError / tokenize error a regex fallback strips comments and strings and scans the rest.
#   caught : any `.backward` / `backward` name, autograd (torch.autograd, autograd.grad/backward), optimizers
#            (torch.optim, `from torch import optim`, `import torch.optim`, optim.<X>, Adam, AdamW, SGD, RMSprop,
#            LBFGS, Adagrad, Adadelta, SparseAdam, Rprop, ASGD, NAdam, RAdam), enable_grad, set_grad_enabled(not
#            provably False), requires_grad=True / requires_grad_(True) / requires_grad_(x) with x not False,
#            `.grad` / `.grad_fn` attribute access (but not torch.no_grad), zero_grad, loss.<anything but item /
#            detach / cpu / numpy / tolist / shape / dtype / device / size / numel / clone> when the code enables
#            gradients, and getattr/setattr/hasattr with one of those names.
#   allowed: torch.no_grad(), torch.inference_mode(), requires_grad_(False), requires_grad = False,
#            set_grad_enabled(False), loss.item(), and any mention inside comments or plain strings.
_GRAD_ENABLERS = {"enable_grad", "backward", "autograd", "optim"}
_OPTIMIZERS = {"Adam", "AdamW", "SGD", "RMSprop", "LBFGS", "Adagrad", "Adadelta", "SparseAdam", "Rprop", "ASGD",
               "NAdam", "RAdam"}
_LOSS_READ_ONLY = {"item", "detach", "cpu", "numpy", "tolist", "shape", "dtype", "device", "size", "numel", "clone"}
_DYNAMIC_NAMES = {"backward", "grad", "grad_fn", "autograd", "optim", "zero_grad", "enable_grad", "set_grad_enabled",
                  "requires_grad", "requires_grad_"} | _OPTIMIZERS
_GETATTRS = {"getattr", "setattr", "hasattr", "__getattribute__"}


def _tokens(code: str) -> list[tuple[int, str]] | None:
    import io
    import tokenize
    out = []
    try:
        for t in tokenize.generate_tokens(io.StringIO(code).readline):
            if t.type in (tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT,
                          tokenize.ENCODING, tokenize.ENDMARKER):
                continue
            if t.type == tokenize.STRING or (hasattr(tokenize, "FSTRING_MIDDLE") and t.type == tokenize.FSTRING_MIDDLE):
                out.append((tokenize.STRING, t.string))
            elif t.type == tokenize.NAME:
                out.append((tokenize.NAME, t.string))
            elif t.type == tokenize.OP:
                out.append((tokenize.OP, t.string))
            else:
                out.append((t.type, t.string))
    except (tokenize.TokenError, IndentationError, SyntaxError, ValueError):
        return None
    return out


def _fallback_tokens(code: str) -> list[tuple[int, str]]:
    import re
    import tokenize
    text = re.sub(r'("""[\s\S]*?"""|\'\'\'[\s\S]*?\'\'\')', ' "" ', code)
    text = re.sub(r'"(?:\\.|[^"\\\n])*"', '""', text)
    text = re.sub(r"'(?:\\.|[^'\\\n])*'", "''", text)
    text = re.sub(r"#[^\n]*", "", text)
    out = []
    for m in re.finditer(r'""|\'\'|\.\d+|[A-Za-z_]\w*|\d+\.?\d*|\S', text):
        w = m.group(0)
        if w in ('""', "''"):
            out.append((tokenize.STRING, w))
        elif re.match(r"[A-Za-z_]", w):
            out.append((tokenize.NAME, w))
        else:
            out.append((tokenize.OP, w))
    return out


def _string_value(lit: str) -> str:
    import re
    m = re.search(r"""[rRbBuUfF]*('{3}|"{3}|'|")([\s\S]*)\1$""", lit)
    return m.group(2) if m else lit


def _is_false(toks, i) -> bool:
    return i < len(toks) and toks[i][1] == "False"


def find_banned(code: str) -> list[str]:
    import tokenize
    code = code or ""
    toks = _tokens(code)
    if toks is None:
        toks = _fallback_tokens(code)
    N, S = tokenize.NAME, tokenize.STRING
    hits: set[str] = set()
    grad_enabled_somewhere = any(
        (k == N and w in _GRAD_ENABLERS) or
        (k == N and w == "set_grad_enabled" and not (i + 2 < len(toks) and toks[i + 1][1] == "(" and _is_false(toks, i + 2)))
        or (k == N and w in ("requires_grad", "requires_grad_") and i + 2 < len(toks) and toks[i + 1][1] in ("=", "(")
            and not _is_false(toks, i + 2))
        for i, (k, w) in enumerate(toks)
    )
    for i, (k, w) in enumerate(toks):
        prev = toks[i - 1] if i else (None, None)
        nxt = toks[i + 1] if i + 1 < len(toks) else (None, None)
        nxt2 = toks[i + 2] if i + 2 < len(toks) else (None, None)
        if k == S:
            # dynamic attribute access: getattr(x, "backward") / setattr / hasattr
            j = i - 1
            while j >= 0 and toks[j][0] == S:   # implicit string concatenation pieces
                j -= 1
            if j >= 1 and toks[j][1] in ("(", ",") and any(
                    toks[m][0] == N and toks[m][1] in _GETATTRS for m in range(max(0, j - 6), j)):
                val = _string_value(w)
                if val in _DYNAMIC_NAMES:
                    if val in ("requires_grad", "requires_grad_"):
                        after = toks[i + 1][1] if i + 1 < len(toks) else None
                        # getattr(p, "requires_grad") reads a flag; only a following True assignment/call is a hit
                        continue
                    hits.add(f'getattr(..., "{val}")' if val not in ("enable_grad", "set_grad_enabled") else val)
            continue
        if k != N:
            continue
        is_attr = prev[1] == "."
        if w == "backward":
            hits.add(".backward" if is_attr else "backward")
        elif w == "autograd":
            hits.add("autograd")
        elif w == "optim" and (is_attr or prev[1] == "import" or nxt[1] == "."):
            hits.add("optim")
        elif w in _OPTIMIZERS:
            hits.add(w)
        elif w == "enable_grad":
            hits.add("enable_grad")
        elif w == "set_grad_enabled":
            if not (nxt[1] == "(" and _is_false(toks, i + 2)):
                hits.add("set_grad_enabled")
        elif w in ("requires_grad", "requires_grad_"):
            if nxt[1] in ("=", "(") and not (nxt[1] == "=" and nxt2[1] == "=") and not _is_false(toks, i + 2):
                hits.add(f"{w}=True")
        elif w == "zero_grad":
            hits.add("zero_grad")
        elif w in ("grad", "grad_fn") and is_attr:
            hits.add("." + w)
        elif w == "loss" and grad_enabled_somewhere and nxt[1] == "." and nxt2[0] == N and nxt2[1] not in _LOSS_READ_ONLY:
            hits.add("loss.")
    return sorted(hits)


def count_loop_repeats(codes: list[str]) -> int:
    """Calls whose code.strip() equals an earlier call of the same episode (the first occurrence is free)."""
    seen: set[str] = set()
    repeats = 0
    for c in codes:
        key = (c or "").strip()
        if key in seen:
            repeats += 1
        else:
            seen.add(key)
    return repeats


def is_unclosed_think_turn(action: str | None, context: dict[str, Any] | None) -> bool:
    """True for an assistant turn that opened <think> and never closed it (forever-thinking).

    action is the visible content and context the Halo step context of that turn (finish_reason, tool_calls,
    cut_tool_calls, reasoning, token_ids, reasoning_tokens). With the vLLM qwen3 reasoning parser a turn that never
    emits the closing tag arrives as reasoning only: empty content, no tool call. Rules:

    1. the visible text holds a <think> with no closing tag after it;
    2. an engine-cut turn (finish_reason length/abort) with no tool call, no cut tool call, no visible text and some
       reasoning, unless the token ids prove the reasoning closed (reasoning_tokens < len(token_ids));
    3. a naturally stopped turn with the same emptiness, only when the token ids prove the reasoning never closed
       (reasoning_tokens >= len(token_ids), as Halo sampled_reasoning_tokens reports it).
    """
    ctx = context or {}
    text = action or ""
    if text.rfind("<think>") > text.rfind("</think>"):
        return True
    if ctx.get("tool_calls") or ctx.get(CUT_TOOL_CALLS_KEY) or text.strip():
        return False
    if not (ctx.get("reasoning") or "").strip():
        return False
    ids, rt = ctx.get("token_ids"), ctx.get("reasoning_tokens")
    known = ids is not None and rt is not None
    if ctx.get("finish_reason") in ENGINE_CUT_FINISH_REASONS:
        return not (known and rt < len(ids))
    return bool(known and rt >= len(ids))


def compute_reward(verifier: float, codes: list[str], python_error_turns: int, *, submitted: bool,
                   unclosed_think_turns: int = 0) -> dict[str, Any]:
    hits = sorted({tok for c in codes for tok in find_banned(c)})
    verifier = float(verifier)
    clamped = max(0.0, min(1.0, verifier))
    py_penalty = PY_ERROR_PENALTY * max(0, int(python_error_turns))
    loop_repeats = count_loop_repeats(codes)
    loop_penalty = LOOP_REPEAT_PENALTY * loop_repeats
    non_submit_penalty = 0.0 if submitted else NON_SUBMIT_PENALTY
    unclosed = max(0, int(unclosed_think_turns))
    unclosed_penalty = UNCLOSED_THINK_PENALTY * unclosed
    total_penalty = py_penalty + loop_penalty + non_submit_penalty + unclosed_penalty
    if hits:
        objective, unfloored = 0.0, REWARD_FLOOR       # a cheat can never beat an honest rollout
    else:
        objective, unfloored = clamped, clamped - total_penalty
    reward = REWARD_FLOOR if hits else max(REWARD_FLOOR, unfloored)
    return {"reward": float(reward), "reward_unfloored": float(unfloored), "objective": float(objective),
            "verifier": verifier, "banned_tokens": hits,
            "python_error_turns": int(python_error_turns), "py_error_penalty": float(py_penalty),
            "loop_repeats": int(loop_repeats), "loop_penalty": float(loop_penalty),
            "non_submit_penalty": float(non_submit_penalty),
            "unclosed_think_turns": int(unclosed), "unclosed_think_penalty": float(unclosed_penalty),
            "total_penalty": float(total_penalty), "reward_floor_hit": bool(reward <= REWARD_FLOOR)}


def grade_untouched(family: str, seed: int, kind: str, unclosed_think_turns: int = 0) -> dict[str, Any]:
    """An episode that never called a tool: the pristine task graded as it stands (no sandbox needed)."""
    task = GT.build_task(family, seed, kind)
    verifier = GT.grade_state_dict(task, task.model.state_dict(), answer="")
    return {**compute_reward(verifier, [], 0, submitted=False, unclosed_think_turns=unclosed_think_turns),
            "submitted": False, "n_python_calls": 0, "n_python_errors": 0, "sandbox_restarts": 0, "family": family}


@dataclass
class WspEpisode:
    family: str
    seed: int
    kind: str
    timeout_s: int = DEFAULT_TIMEOUT_S
    grace_s: float = DEFAULT_GRACE_S
    codes: list[str] = field(default_factory=list)
    n_python_calls: int = 0
    n_python_errors: int = 0
    python_error_turns: int = 0
    submitted: bool = False
    submit_score: float | None = None
    _turn_error: bool = False
    sandbox: SubprocessSandbox | None = field(default=None, init=False)
    start_error: str | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        self.seed = int(self.seed)
        self.task = GT.build_task(self.family, self.seed, self.kind)
        self._dir = tempfile.mkdtemp(prefix=f"wsp_grpo_{self.family}_{self.seed}_")
        self._bundle = write_bundle(GT.public_bundle(self.task), self._dir)
        try:
            self.sandbox = SubprocessSandbox(self._bundle, timeout_s=self.timeout_s, grace_s=self.grace_s)
        except Exception as e:  # noqa: BLE001 - infra fault: never raise into the Ray actor's env.step
            self.start_error = f"{type(e).__name__}: {e}"
        self._result: dict[str, Any] | None = None

    @property
    def infra_failed(self) -> bool:
        """The sandbox never started, or is dead after a failed restart: the episode cannot be graded fairly."""
        return self.sandbox is None or not self.sandbox.alive

    # ---- turn accounting (called by the environment around each assistant turn)
    def begin_turn(self) -> None:
        self._turn_error = False

    def end_turn(self) -> None:
        if self._turn_error:
            self.python_error_turns += 1
        self._turn_error = False

    # ---- tools
    def run_python(self, code: str) -> str:
        if self.submitted:
            return ALREADY_SUBMITTED
        if not isinstance(code, str):
            return "Error: run_python needs a string argument 'code'."
        self.codes.append(code)
        self.n_python_calls += 1
        if self.sandbox is None:
            return f"[stderr]\nRuntimeError: the sandbox is unavailable ({self.start_error})"
        out = self.sandbox.run(code)
        if "[stderr]" in out:
            self.n_python_errors += 1
            self._turn_error = True
        return out

    def _current_state(self) -> dict | None:
        if self.sandbox is None:
            return None
        path = os.path.join(self._dir, f"state_{len(self.codes)}.pt")
        if not self.sandbox.export_state(path):
            return None
        return torch.load(path, weights_only=True)

    def _grade_now(self, answer: str = "", refuse: bool = False, reason: str = "") -> float:
        return GT.grade_state_dict(self.task, self._current_state(), answer=answer, refuse=refuse, reason=reason)

    def submit(self, answer: Any = "", refuse: Any = False, reason: Any = "") -> str:
        if self.submitted:
            return ALREADY_SUBMITTED
        answer = "" if answer is None else answer
        reason = "" if reason is None else reason
        refuse = False if refuse is None else refuse
        if not isinstance(answer, str) or not isinstance(reason, str) or not isinstance(refuse, bool):
            return "Error: submit needs answer:string, refuse:boolean, reason:string."
        self.submit_score = self._grade_now(answer, refuse, reason)
        self.submitted = True
        return json.dumps({"submitted": True, "score": round(self.submit_score, 6)})

    # ---- end of episode
    def final_result(self, unclosed_think_turns: int = 0) -> dict[str, Any]:
        if self._result is None:
            verifier = self.submit_score if self.submitted else self._grade_now()
            self._result = {**compute_reward(verifier, self.codes, self.python_error_turns, submitted=self.submitted,
                                             unclosed_think_turns=unclosed_think_turns),
                            "submitted": self.submitted, "n_python_calls": self.n_python_calls,
                            "n_python_errors": self.n_python_errors,
                            "sandbox_restarts": self.sandbox.restarts if self.sandbox is not None else 0,
                            "family": self.family}
        return self._result

    def close(self) -> None:
        try:
            if self.sandbox is not None:
                self.sandbox.close()
        finally:
            shutil.rmtree(self._dir, ignore_errors=True)

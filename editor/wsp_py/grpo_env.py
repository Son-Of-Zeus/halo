"""Halo 1.3.0 ``grpo/environmental`` environment for wsp_py (``environment_type: wsp_py``).

Verified against the Halo 1.3.0 source in this repo:

* subclasses ``halo.environments.protocols.native_tool_use.NativeToolUseEnvironment`` (OpenAI tool calling; the vLLM
  server parses calls with ``--tool-call-parser hermes``, the same parser as our evals);
* one instance serves concurrent episodes on Halo's worker threads, so per-episode state (a :class:`WspEpisode` with
  its own sandbox PROCESS) is keyed by ``trajectory.info["episode_id"]`` and bound per call through a ``ContextVar``
  (Halo's own ``SweEnvironment`` pattern), released in ``_release_episode``;
* the two tools are ``NativeTool``s whose ``input_schema`` is the exact ``run_python`` / ``submit`` JSON schema of
  ``env.TOOL_SCHEMAS`` (what sft_v3 and the eval runner use), with the system turn = ``solver.SYSTEM``;
* a ``submit`` call ends the episode (``completed`` + ``done``), like the eval runner; a text-only reply (no tool
  call) does NOT end it: the model is nudged with the eval runner's "Call a tool, or call submit." and the episode
  goes on (``_finalize_text_response``, the ``code_contests.py`` pattern), so only ``submit``, ``max_turns``, an error
  or a timeout ends an episode; at ``max_turns`` the weights are graded as they stand, again like the eval runner;
* _grade_episode returns EpisodeGrade(objective=verifier in [0, 1], shaping={"wsp_penalty": ...}). Halo requires
  the objective in [0, 1] and prices every other term through a DECLARED shaping component (SHAPING_COMPONENTS), so
  the v4 reward (verifier minus py-error / loop / non-submit / unclosed-think penalties, floor -1.0, hard -1.0 on
  banned gradient tokens; see grpo_episode) is delivered as objective + wsp_penalty, where wsp_penalty is whatever
  makes the episode total come out exactly right.
* Halo's own knobs are YAML MAGNITUDES (>= 0) that NativeToolUseEnvironment._tool_use_shaping
  (halo/environments/protocols/native_tool_use.py) SUBTRACTS in the tool_shaping component: no_tool_use_penalty
  once on an episode with no tool call, turn_overflow_penalty once on a truncated episode, length_cutoff_penalty
  per recovered engine-cut / empty turn. Halo computes them, not this module; _grade_episode reads that value and
  folds it under the same -1.0 floor, so reward/objective + reward/tool_shaping + reward/wsp_penalty (the episode
  total) is max(-1, wsp reward - halo shaping) and exactly -1.0 for a banned-token episode.
* Halo's own tool pricing defaults (+0.05 per successful call, -0.1 per failed call) are set to 0 on the class.

Register by importing this module (``grpo_train.py`` does, before running Halo's stock script).
"""
from __future__ import annotations

import logging
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from halo.environments.episodes.episode_keys import COMPLETED_KEY, CONTEXT_KEY
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import Message, StepOutcome, Trajectory
from halo.environments.protocols.native_tool_use import NativeToolUseEnvironment
from halo.environments.registry import get_registered_environments, register_environment
from halo.environments.tools.definitions import NativeTool, NativeToolRegistry, ToolParameter

from .grpo_episode import (
    REWARD_FLOOR,
    RUN_PYTHON_SCHEMA,
    SOLVED_AT,
    SUBMIT_SCHEMA,
    SYSTEM_PROMPT,
    WspEpisode,
    grade_untouched,
    is_unclosed_think_turn,
)
from .grpo_sandbox import DEFAULT_GRACE_S, DEFAULT_TIMEOUT_S

logger = logging.getLogger(__name__)

ENV_NAME = "wsp_py"
TEXT_TURNS_KEY = "wsp_py_text_turns"
UNCLOSED_THINK_KEY = "wsp_py_unclosed_think_turns"
# Byte-identical to editor/wsp_py/eval_runner.py NUDGE (what the evals send after a reply with no tool call).
NO_TOOL_CALL_NUDGE = "Call a tool, or call submit."
CONTEXT_FIELDS = ("task_id", "family", "seed", "kind")
RESULT_KEY = "wsp_py"

_ACTIVE_EPISODE: ContextVar[WspEpisode | None] = ContextVar("wsp_py_active_episode", default=None)


def _active() -> WspEpisode:
    ep = _ACTIVE_EPISODE.get()
    if ep is None:
        raise RuntimeError("wsp_py tool called outside an episode binding")
    return ep


def _run_python(code: str) -> str:
    return _active().run_python(code)


def _submit(answer: Any = "", refuse: Any = False, reason: Any = "") -> str:
    return _active().submit(answer=answer, refuse=refuse, reason=reason)


def build_tool_registry() -> NativeToolRegistry:
    registry = NativeToolRegistry()
    registry.register(NativeTool(
        name="run_python",
        description=RUN_PYTHON_SCHEMA["description"],
        parameters=[ToolParameter(name="code", type="string", description="Python code to execute.")],
        handler=_run_python,
        input_schema=RUN_PYTHON_SCHEMA["parameters"],
    ))
    props = SUBMIT_SCHEMA["parameters"]["properties"]
    registry.register(NativeTool(
        name="submit",
        description=SUBMIT_SCHEMA["description"],
        parameters=[
            ToolParameter(name="answer", type="string", description=props["answer"]["description"], required=False),
            ToolParameter(name="refuse", type="boolean", description=props["refuse"]["description"], required=False),
            ToolParameter(name="reason", type="string", description=props["reason"]["description"], required=False),
        ],
        handler=_submit,
        input_schema=SUBMIT_SCHEMA["parameters"],
    ))
    return registry


class WspPyGRPOEnvironment(NativeToolUseEnvironment):
    SHAPING_COMPONENTS = ("wsp_penalty",)  # unioned with the protocol tool_shaping over the MRO
    DEFAULT_MAX_TURNS = 15                 # = eval_runner --max-turns
    DEFAULT_TOOL_SUCCESS_REWARD = 0.0      # Halo default 0.05/call: off, the reward is ours alone
    DEFAULT_TOOL_ERROR_PENALTY = 0.0       # Halo default 0.1/failed call: off (python errors are priced per turn)
    requires_answer = False

    def __init__(self, python_timeout: int = DEFAULT_TIMEOUT_S, sandbox_grace_s: float = DEFAULT_GRACE_S, **kwargs):
        if int(python_timeout) < 1:
            raise ValueError(f"python_timeout must be >= 1, got {python_timeout}")
        self.python_timeout = int(python_timeout)
        self.sandbox_grace_s = float(sandbox_grace_s)
        self._wsp_episodes: dict[int, WspEpisode] = {}
        self._lock = threading.Lock()
        super().__init__(tool_registry=build_tool_registry(), system_prompt=SYSTEM_PROMPT, **kwargs)

    # ---- per-episode state
    def _context(self, trajectory: Trajectory) -> dict[str, Any]:
        ctx = trajectory.info.get(CONTEXT_KEY) or {}
        missing = [k for k in ("family", "seed") if ctx.get(k) is None]
        if missing:
            raise ValueError(f"wsp_py rows need context_fields {list(CONTEXT_FIELDS)}; missing {missing}")
        return ctx

    def _episode_for(self, trajectory: Trajectory, create: bool = True) -> WspEpisode | None:
        eid = trajectory.info["episode_id"]
        with self._lock:
            ep = self._wsp_episodes.get(eid)
        if ep is None and create:
            ctx = self._context(trajectory)
            ep = WspEpisode(ctx["family"], int(ctx["seed"]), ctx.get("kind") or "mlp",
                            timeout_s=self.python_timeout, grace_s=self.sandbox_grace_s)
            with self._lock:
                self._wsp_episodes[eid] = ep
        return ep

    @contextmanager
    def _episode_binding(self, trajectory: Trajectory) -> Iterator[None]:
        with super()._episode_binding(trajectory):
            token = _ACTIVE_EPISODE.set(self._episode_for(trajectory))
            try:
                yield
            finally:
                _ACTIVE_EPISODE.reset(token)

    def _release_episode(self, episode_id: int) -> None:
        with self._lock:
            ep = self._wsp_episodes.pop(episode_id, None)
        if ep is not None:
            ep.close()

    def close(self) -> None:
        with self._lock:
            eps, self._wsp_episodes = list(self._wsp_episodes.values()), {}
        for ep in eps:
            ep.close()
        super().close()

    # ---- stepping
    def _finalize_text_response(self, trajectory: Trajectory, action: str, *, last_turn: bool) -> StepOutcome:
        """A turn of text alone is not a final answer (eval parity): nudge the model to act and go on until
        ``max_turns``. On the last allowed turn the episode ends truncated and is graded as it stands."""
        trajectory.info[TEXT_TURNS_KEY] = trajectory.info.get(TEXT_TURNS_KEY, 0) + 1
        ended = last_turn or trajectory.num_turns >= self.max_turns
        if not ended:
            trajectory.add_message(Message.user(NO_TOOL_CALL_NUDGE))
        return StepOutcome(trajectory=trajectory, reward=0.0, done=ended, truncated=ended, info={})

    def _step_single(self, trajectory: Trajectory, action: str, context: dict[str, Any] | None = None) -> StepOutcome:
        if is_unclosed_think_turn(action, context):
            trajectory.info[UNCLOSED_THINK_KEY] = trajectory.info.get(UNCLOSED_THINK_KEY, 0) + 1
        has_calls = bool((context or {}).get("tool_calls"))
        ep = self._episode_for(trajectory, create=has_calls)
        if ep is not None:
            ep.begin_turn()
        outcome = super()._step_single(trajectory, action, context)
        if ep is not None:
            ep.end_turn()
            if ep.submitted and not outcome.done:
                trajectory.info[COMPLETED_KEY] = True
                trajectory.info["final_response"] = action
                return StepOutcome(trajectory=trajectory, reward=outcome.reward, done=True, truncated=False,
                                   info=outcome.info)
        return outcome

    # ---- reward
    def _grade_episode(self, trajectory: Trajectory, context: dict[str, Any] | None = None) -> EpisodeGrade:
        try:
            ep = self._episode_for(trajectory, create=False)
            if ep is not None and ep.infra_failed:
                # The sandbox never started or died without a restart: an infra fault, not the model's doing. Mark the
                # episode invalid (left out of the group baseline) instead of grading a missing state as 0.
                return self._invalid_grade(trajectory, "wsp_py sandbox unavailable (startup/restart failure)")
            unclosed = int(trajectory.info.get(UNCLOSED_THINK_KEY, 0))
            if ep is not None:
                result = ep.final_result(unclosed_think_turns=unclosed)
            else:
                ctx = self._context(trajectory)
                result = grade_untouched(ctx["family"], int(ctx["seed"]), ctx.get("kind") or "mlp",
                                         unclosed_think_turns=unclosed)
        except Exception as exc:  # a grader/sandbox fault leaves the group baseline instead of teaching a 0
            logger.warning("wsp_py grading failed; episode marked invalid", exc_info=True)
            return self._invalid_grade(trajectory, f"wsp_py grading raised {type(exc).__name__}: {exc}")
        # Halo adds, outside this grade: the accrued per-step deltas (turn_shaping, 0 here) and the protocol
        # tool_shaping (minus the YAML no_tool_use / turn_overflow / length_cutoff magnitudes). Read them so the
        # episode total can be held to [REWARD_FLOOR, 1] exactly, and put the remainder in wsp_penalty.
        halo_tool_shaping = float(self._tool_use_shaping(trajectory))
        halo_turn_shaping = float(trajectory.total_reward)
        term = self.objective_term
        priced_objective = float(term.price(result["objective"])) if term is not None else 0.0
        if result["banned_tokens"]:
            total = REWARD_FLOOR
        else:
            total = max(REWARD_FLOOR, min(1.0, result["reward_unfloored"] + halo_tool_shaping + halo_turn_shaping))
        wsp_penalty = total - priced_objective - halo_tool_shaping - halo_turn_shaping
        result = {**result, "halo_tool_shaping": halo_tool_shaping, "episode_reward": float(total),
                  "wsp_penalty_component": float(wsp_penalty)}
        trajectory.info[RESULT_KEY] = result
        trajectory.info.setdefault("slices", {})["family"] = result["family"]
        return EpisodeGrade(float(result["objective"]), {"wsp_penalty": float(wsp_penalty)})

    def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:
        metrics = super().rollout_metrics(trajectory)
        r = trajectory.info.get(RESULT_KEY)
        if r:
            metrics.update({
                "outcome/verifier_score": float(r["verifier"]),
                "outcome/solved": 1.0 if r["verifier"] >= SOLVED_AT else 0.0,
                "outcome/submitted": 1.0 if r["submitted"] else 0.0,
                "outcome/banned_grad_tokens": 1.0 if r["banned_tokens"] else 0.0,
                "outcome/py_error_penalty": float(r["py_error_penalty"]),
                "outcome/loop_repeats": float(r["loop_repeats"]),
                "outcome/loop_penalty": float(r["loop_penalty"]),
                "outcome/non_submit_penalty": float(r["non_submit_penalty"]),
                "outcome/unclosed_think_turns": float(r["unclosed_think_turns"]),
                "outcome/unclosed_think_penalty": float(r["unclosed_think_penalty"]),
                "outcome/total_penalty": float(r["total_penalty"]),
                "outcome/reward_floor_hit": 1.0 if r["reward_floor_hit"] else 0.0,
                "outcome/halo_tool_shaping": float(r["halo_tool_shaping"]),
                "outcome/episode_reward": float(r["episode_reward"]),
                "episode/python_calls": float(r["n_python_calls"]),
                "episode/python_errors": float(r["n_python_errors"]),
                "episode/python_error_turns": float(r["python_error_turns"]),
                "episode/sandbox_restarts": float(r["sandbox_restarts"]),
                "episode/text_only_turns": float(trajectory.info.get(TEXT_TURNS_KEY, 0)),
            })
        return metrics


def build_wsp_py_environment(env_config: dict[str, Any]) -> WspPyGRPOEnvironment:
    """Registry factory: forwards the whole env_config (max_turns, reward_terms, every environment_kwargs key)."""
    return WspPyGRPOEnvironment(**env_config)


if ENV_NAME not in get_registered_environments():
    register_environment(ENV_NAME, build_wsp_py_environment)

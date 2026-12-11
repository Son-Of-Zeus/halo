"""The two-tool episode environment: ``run_python`` and ``submit``.

Wraps a Task (from ``tasks.py``) in a persistent sandbox. Edits to ``model`` made
inside ``run_python`` persist across turns and are what ``submit`` grades.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable

import torch

from .sandbox import Sandbox

# OpenAI / Qwen3-style tool schema for Nemotron-Orchestrator-8B.
TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "run_python",
            "description": (
                "Execute Python in a persistent sandbox that holds the target network. "
                "Available names: torch, numpy (np), math, model (the live torch.nn.Module "
                "you are editing), state_dict (model.state_dict()), probe_x, probe_y (a small "
                "probe batch; never the hidden test split), and task_meta (layer names, shapes, "
                "class names). Edits to model persist across calls. print() to inspect. "
                "5s timeout; output truncated to 4000 chars."
            ),
            "parameters": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "code": {"type": "string", "description": "Python code to execute."}
                },
                "required": ["code"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit",
            "description": (
                "Freeze the current model and/or answer and run the hidden deterministic grader "
                "on held-out test data. Returns a score in [0.0, 1.0]. For an impossible request, "
                "call with refuse=True and a reason."
            ),
            "parameters": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "answer": {"type": "string", "description": "Free-text answer for diagnostic tasks."},
                    "refuse": {"type": "boolean", "description": "True to refuse an impossible request."},
                    "reason": {"type": "string", "description": "Why the request is refused."},
                },
                "required": [],
            },
        },
    },
]


@dataclass
class Episode:
    task: Any
    timeout_s: int = 5
    _sandbox: Sandbox = field(init=False)
    submitted: bool = field(default=False, init=False)
    score: float = field(default=0.0, init=False)

    def __post_init__(self) -> None:
        env = {
            "model": self.task.model,
            "state_dict": self.task.model.state_dict(),
            "probe_x": self.task.probe_x,
            "probe_y": self.task.probe_y,
            "task_meta": self.task.meta,
        }
        # extra read-only objects a few families expose (e.g. merge sub-nets)
        env.update(getattr(self.task, "extra_env", {}))
        self._sandbox = Sandbox(env, timeout_s=self.timeout_s)

    def run_python(self, code: str) -> str:
        return self._sandbox.run(code)

    def submit(self, answer: str = "", refuse: bool = False, reason: str = "") -> dict[str, Any]:
        self.score = float(self.task.grade(self.task.model, answer=answer, refuse=refuse, reason=reason))
        self.submitted = True
        return {"submitted": True, "score": round(self.score, 6)}

    # convenience for scripted traces / replay
    def call(self, name: str, arguments: dict[str, Any]) -> str:
        if name == "run_python":
            return self.run_python(arguments["code"])
        if name == "submit":
            return json.dumps(self.submit(**arguments))
        raise ValueError(f"unknown tool {name}")
